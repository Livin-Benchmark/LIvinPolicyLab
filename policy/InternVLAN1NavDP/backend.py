"""Pinned native InternVLA-N1 S2 + RGB-D NavDP S1, synchronous RPC scheduling."""
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image
import torch


class NavDPBackend:
    def __init__(self, config):
        self.plan_step_gap = config.get('plan_step_gap', 4)
        if type(self.plan_step_gap) is not int or self.plan_step_gap < 0:
            raise ValueError('plan_step_gap must be a nonnegative integer')
        checkpoint = Path(config['model_path']).resolve()
        if json.loads((checkpoint / 'config.json').read_text()).get('system1') != 'navdp_async':
            raise ValueError('Expected official navdp_async config; no other variant is accepted')
        source = Path(config['source_path']).resolve()
        sys.path.insert(0, str(source))
        # Use the upstream vendored diffusion_policy positional embedding only;
        # no simulator/training dependency initializer is needed for inference.
        sys.path.insert(0, str(source / 'internnav/model/encoder'))
        from .native_imports import prepare_depth_encoder_namespace
        prepare_depth_encoder_namespace(source)
        from internnav.model.encoder import navdp_backbone
        # This is only constructor asset relocation; full checkpoint restores all
        # learned RGB/depth encoder parameters. No depth estimator is executed.
        defaults = list(navdp_backbone.DAT_RGBD_Patch_Backbone.__init__.__defaults__)
        assert defaults[4] == 'checkpoints/depth_anything_v2_vits.pth' or Path(defaults[4]).name == 'depth_anything_v2_vits.pth'
        defaults[4] = str(Path(config['backbone_path']).resolve())
        navdp_backbone.DAT_RGBD_Patch_Backbone.__init__.__defaults__ = tuple(defaults)
        from internnav.model.basemodel.internvla_n1.internvla_n1_policy import InternVLAN1Net, InternVLAN1ModelConfig
        from internnav.model.utils.vln_utils import traj_to_actions
        self.traj_to_xy = traj_to_actions
        native = dict(policy_name='InternVLAN1_Policy', state_encoder=None,
                      model_path=str(Path(config['model_path']).resolve()), device='cuda:0',
                      num_frames=32, num_history=8, num_future_steps=4,
                      continuous_traj=True, resize_w=384, resize_h=384)
        self.policy = InternVLAN1Net(InternVLAN1ModelConfig(model_cfg={'model': native})).eval()
        if self.policy.model.config.system1 != 'navdp_async':
            raise ValueError('Expected official navdp_async checkpoint')
        self.reset()

    def reset(self):
        self.policy.reset()
        self.policy.input_images = []
        self.policy.past_key_values = None
        self.policy.model.rope_deltas = None
        self.last_s2_idx = -100
        self.output_latent = self.goal_rgb = self.goal_depth = None
        self.rgb = self.depth = None
        self.recorded = False

    def observe(self, rgb, depth):
        self.rgb, self.depth = rgb, depth
        self.recorded = False

    def continue_stage(self):
        # A new instruction needs a new S2 goal. Keep native visual history and
        # episode_idx; the next normal s2_step rebuilds its instruction prompt.
        self.output_latent = self.goal_rgb = self.goal_depth = None
        self.rgb = self.depth = None

    def advance(self):
        if not self.recorded:
            self.policy.step_no_infer(self.rgb, self.depth, None)
            self.recorded = True
        self.rgb = self.depth = None

    @torch.inference_mode()
    def generate(self, instruction, down=None):
        # Native realworld step compares history count BEFORE S2, saves AFTER.
        if self.policy.episode_idx - self.last_s2_idx > self.plan_step_gap or self.output_latent is None:
            output = self.policy.s2_step(self.rgb, self.depth, None, instruction, None)
            self.recorded = True
            self.last_s2_idx = self.policy.episode_idx
            goal_rgb, goal_depth = self.rgb, self.depth
            if output.output_action is not None and 5 in output.output_action:
                if output.output_action != [5]:
                    raise ValueError('Mixed look-down sequence is unsupported')
                if down is None:
                    raise ValueError('NavDP requested look-down; supply aligned down RGB-D at the same pose')
                goal_rgb, goal_depth = down
                output = self.policy.s2_step(goal_rgb, goal_depth, None, instruction, None, look_down=True)
                self.last_s2_idx = self.policy.episode_idx
            self.output_latent = output.output_latent
            self.goal_rgb, self.goal_depth = goal_rgb.copy(), goal_depth.copy()
            if output.output_action is not None:
                return output.output_action
            if self.output_latent is None:
                raise ValueError('Native S2 returned neither action nor latent')
        else:
            self.policy.step_no_infer(self.rgb, self.depth, None)
            self.recorded = True
        return {'continuous_xy': self.predict_xy()}

    @torch.inference_mode()
    def predict_xy(self):
        # Exact native realworld preprocessing: PIL resize; RGB /255, raw meters.
        rgbs = [np.asarray(Image.fromarray(x).resize((224, 224))) / 255.0
                for x in (self.goal_rgb, self.rgb)]
        depths = [np.asarray(Image.fromarray(x).resize((224, 224)))
                  for x in (self.goal_depth, self.depth)]
        images = torch.from_numpy(np.stack(rgbs)).unsqueeze(0).to(self.policy.device)
        depths = torch.from_numpy(np.stack(depths)).unsqueeze(0).unsqueeze(-1).to(self.policy.device)
        prediction = self.policy.model.generate_traj(self.output_latent, images, depths)
        return self.traj_to_xy(prediction, use_discrate_action=False)
