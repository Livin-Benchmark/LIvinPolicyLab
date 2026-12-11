"""Native Slowfast prompts, image preprocessing and coordinate conditioning."""
import ast
import math
from pathlib import Path
import random

import numpy as np
from PIL import Image


def native_helpers(source, torch):
    path = Path(source) / 'infer_ovon_slowfast/qwen_utils.py'
    tree = ast.parse(path.read_text())
    names = {'process_vision', 'rescale_image_with_long_edge_and_random_scale',
             'rescale_image_to_fixed_size', 'crop_resize_image_magic_resolution',
             'round_by_factor', 'floor_by_factor', 'ceil_by_factor', 'smart_resize', 'preprocess'}
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    if {n.name for n in functions} != names:
        raise ValueError('Pinned upstream image helpers changed')
    namespace = dict(np=np, math=math, random=random, torch=torch, Image=Image)
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), 'exec'), namespace)
    fast = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'get_result_fast')
    prompt = next(ast.literal_eval(n.value) for n in ast.walk(fast)
                  if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'content_text'
                                                      for t in n.targets))
    return namespace['process_vision'], namespace['preprocess'], prompt


class NativeBackend:
    def __init__(self, config):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        self.process_vision, self.preprocess, self.prompt = native_helpers(config['source_path'], torch)
        self.model, loading = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            config['model_path'], torch_dtype=torch.bfloat16, device_map={'': config.get('device', 'cuda:0')},
            attn_implementation='flash_attention_2', output_loading_info=True, local_files_only=True)
        if any(loading.get(k) for k in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')):
            raise ValueError('OmniNav Slowfast checkpoint mismatch: ' + str(loading))
        self.model.eval()
        self.processor = AutoProcessor.from_pretrained(config['model_path'], min_pixels=56*56,
                                                       max_pixels=4480*4480, local_files_only=True)
        tokens = [f'<input_pos{i}>' for i in range(1, 6)] + ['<input_target>']
        self.token_ids = self.processor.tokenizer.convert_tokens_to_ids(tokens)
        if self.token_ids != list(range(151665, 151671)):
            raise ValueError('Wrong coordinate-conditioned tokenizer/checkpoint')
        self.model.special_token2id = dict(zip(tokens, self.token_ids))

    def reset(self):
        self.history = []
        self.model.rope_deltas = None

    def predict(self, inputs):
        import torch
        pose = np.array([*inputs['odometry']['xy'], inputs['odometry']['yaw']], dtype=float)
        self.history.append((inputs['rgb'], pose))
        start, end = max(0, len(self.history) - 12), max(0, len(self.history) - 2)
        indices = np.linspace(start, end, 4, dtype=int).tolist()
        images = [self.history[i][0] for i in indices] + [inputs['left_rgb'], inputs['rgb'], inputs['right_rgb']]
        c, s = math.cos(pose[2]), math.sin(pose[2])
        local = []
        for index in indices:
            dx, dy = self.history[index][1][:2] - pose[:2]
            local.append([s * dx - c * dy, c * dx + s * dy])
        goal = inputs['pointgoal']
        local.extend([[0., 0.], [-goal[1], goal[0]]])
        local = np.round(local, 2)
        messages = [{'role': 'user', 'content': [{'type': 'image', 'image': images},
                                                {'type': 'text', 'text': self.prompt}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        text = text.replace('<|vision_start|><|image_pad|><|vision_end|>', '').replace(
            '<image>', '<|vision_start|><|image_pad|><|vision_end|>')
        image_inputs, _ = self.process_vision(images)
        image_inputs = self.preprocess(image_inputs)
        batch = self.processor(text=text, images=image_inputs, padding=True, padding_side='left',
                               return_tensors='pt').to(self.model.device)
        batch['input_waypoints'] = torch.tensor(local, dtype=torch.float32, device=self.model.device)[None] / .3
        if any((batch['input_ids'] == value).sum().item() != 1 for value in self.token_ids):
            raise ValueError('Native prompt must contain each coordinate token once')
        self.model.rope_deltas = None
        with torch.inference_mode():
            points, arrivals, sine, cosine = self.model.forward(
                **batch, action_former=True, gt_waypoints=0, train=False, train_branch=['continue'])
        return dict(waypoints=points.float().cpu().numpy()[0],
                    headings=torch.atan2(sine, cosine).float().cpu().numpy()[0],
                    arrivals=arrivals.float().cpu().numpy()[0])
