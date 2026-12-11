import asyncio
from collections import deque
import copy
import importlib
import math
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import yaml
from LivinPolicyLab.policy.InternVLAN1NavDP.model import Model, continuous_result
from LivinPolicyLab.policy.InternVLAN1NavDP.backend import NavDPBackend
from LivinPolicyLab.utils.process_data import encode_image_bit, decode_obs_images

CONFIG = yaml.safe_load(open('policy/InternVLAN1NavDP/deploy.yml'))


def packet(color=70, depth=2.0):
    rgb = np.zeros((24, 32, 3), np.uint8)
    rgb[:] = [color, 20, 150]
    return dict(instruction='Go forward.', vision=dict(front=dict(color=rgb,depth=np.full((24,32),depth,np.float32))))


class FakeBackend:
    def __init__(self, outputs):
        self.outputs = deque(outputs)
        self.reset()
    def reset(self):
        self.history=[]
    def observe(self,rgb,depth):
        self.rgb,self.depth=rgb,depth
    def advance(self):
        self.history.append((self.rgb.copy(),self.depth.copy()))
    def generate(self,*args):
        value=self.outputs.popleft()
        if isinstance(value,Exception):raise value
        return value


class AdapterTests(unittest.TestCase):
    def test_stage_continuation_preserves_history_and_replans_instruction(self):
        class Policy:
            device = 'cpu'
            def reset(self):
                self.episode_idx = 0
                self.rgb_list = []
            def step_no_infer(self, rgb, *_):
                self.episode_idx += 1
                self.rgb_list.append(rgb.copy())
            def s2_step(self, rgb, depth, pose, instruction, intrinsic):
                instructions.append(instruction)
                self.step_no_infer(rgb)
                return SimpleNamespace(output_action=[0], output_latent=object())
        instructions = []
        backend = NavDPBackend.__new__(NavDPBackend)
        backend.policy = Policy()
        backend.policy.model = SimpleNamespace(rope_deltas=None)
        backend.plan_step_gap = 4
        backend.predict_xy = lambda: self.fail('Must replan after a stage STOP')
        model = Model(CONFIG, backend=backend)
        model.update_obs(packet())
        self.assertTrue(model.get_action()['stop'])
        history = backend.policy.rgb_list
        model.advance_stage(dict(instruction='Go to the next object.', stage_index=1))
        self.assertIs(backend.policy.rgb_list, history)
        self.assertEqual(backend.policy.episode_idx, 1)
        obs = packet(); obs['instruction'] = 'Go to the next object.'
        model.update_obs(obs)
        self.assertTrue(model.get_action()['stop'])
        self.assertEqual(instructions, ['Go forward.', 'Go to the next object.'])
        self.assertEqual(len(history), 2)

    def test_first_distance_crossing_and_no_interpolation(self):
        xy = np.column_stack((np.arange(33) * .11, np.zeros(33)))
        result = continuous_result(xy)
        np.testing.assert_array_equal(np.array(result['trajectory'])[:, :2], xy[:4])
        self.assertFalse(result['stop'])
        boundary = np.column_stack((np.arange(33) * .125, np.zeros(33)))
        self.assertEqual(len(continuous_result(boundary, .25)['trajectory']), 3)

    def test_heading_crossing_in_both_directions_before_distance(self):
        for sign in (-1, 1):
            xy = np.zeros((33, 2))
            xy[1] = [.05, 0]
            xy[2:] = [.1, sign * .05]
            result = continuous_result(xy)
            self.assertEqual(len(result['trajectory']), 3)
            self.assertAlmostEqual(result['trajectory'][-1][2], sign * math.pi / 4)
        # Exactly the configured heading boundary is included.
        xy = np.column_stack((np.arange(33) * .01, np.arange(33) * .01))
        self.assertEqual(len(continuous_result(xy, .3, 45)['trajectory']), 2)

    def test_short_prediction_is_full_and_distance_is_not_path_length(self):
        # Small oscillations exceed .3 m in path length, but not displacement.
        # Disable only the heading crossing for this test with the valid 180° limit;
        # use smooth <180° zigzags so neither condition is reached.
        xy = np.column_stack((np.arange(33)*.004, (np.arange(33)%2)*.02))
        self.assertGreater(np.linalg.norm(np.diff(xy,axis=0),axis=1).sum(), .3)
        self.assertEqual(len(continuous_result(xy,.3,170)['trajectory']),33)
        zero = continuous_result(np.zeros((33,2)))
        self.assertEqual(len(zero['trajectory']),33)
        self.assertFalse(zero['stop'])
        with self.assertRaises(ValueError):continuous_result(xy[:7])
        invalid=xy.copy();invalid[-1,0]=np.nan
        with self.assertRaises(ValueError):continuous_result(invalid)

    def test_configured_prefix_replans_and_preserves_stop(self):
        xy = np.column_stack((np.arange(33) * .11, np.zeros(33)))
        backend = FakeBackend([{'continuous_xy': xy}, {'continuous_xy': xy}, [0]])
        model = Model(CONFIG, backend=backend)
        for i in range(2):
            model.update_obs(packet(10+i))
            np.testing.assert_allclose(np.array(model.get_action()['trajectory'])[:,:2],xy[:4])
        self.assertEqual(len(backend.history),2)
        model.update_obs(packet())
        self.assertTrue(model.get_action()['stop'])
        for name in ['prefix_distance_m','prefix_yaw_degrees']:
            for bad in [0,-1,True,float('nan'),float('inf'),'0.3',None]:
                with self.subTest(name=name,value=bad),self.assertRaises(ValueError):
                    Model(dict(CONFIG,**{name:bad}),backend=FakeBackend([]))
        with self.assertRaises(ValueError):Model(dict(CONFIG,prefix_yaw_degrees=181),backend=FakeBackend([]))
        with self.assertRaisesRegex(ValueError,'execution_points'):
            Model(dict(CONFIG,execution_points=6),backend=FakeBackend([]))

    def test_depth_required_owned_and_no_channel_swap(self):
        backend=FakeBackend([[1]])
        model=Model(CONFIG,backend=backend)
        obs=packet();original=obs['vision']['front']['color'].copy()
        obs['vision']['front']['color']=encode_image_bit(original)
        decoded=decode_obs_images(obs)
        model.update_obs(decoded)
        saved=model.rgb.copy();saved_depth=model.depth.copy()
        decoded['vision']['front']['color'][:]=0
        decoded['vision']['front']['depth'][:]=0
        np.testing.assert_array_equal(model.rgb,saved)
        np.testing.assert_array_equal(model.depth,saved_depth)
        self.assertGreater(model.rgb[0,0,2],model.rgb[0,0,0])
        bad=packet();del bad['vision']['front']['depth']
        with self.assertRaises(ValueError):model.update_obs(bad)
        for depth in [np.zeros((2,2),np.float32),np.full((24,32),np.nan),np.ones((24,32),np.uint16)]:
            bad=packet();bad['vision']['front']['depth']=depth
            with self.assertRaises(ValueError):model.update_obs(bad)

    def test_queue_history_reset_stop_and_errors(self):
        backend=FakeBackend([[2,1,0],RuntimeError('native failure')])
        model=Model(CONFIG,backend=backend)
        model.update_obs(packet(10));model.update_obs(packet(11))
        self.assertEqual(len(backend.history),1)
        result=model.get_action();self.assertGreater(result['trajectory'][0][2],0)
        model.update_obs(packet(12));self.assertEqual(model.get_action()['trajectory'],[[.25,0.,0.]])
        model.update_obs(packet(13));self.assertTrue(model.get_action()['stop'])
        self.assertEqual(len(backend.history),4)
        with self.assertRaises(ValueError):model.update_obs(packet())
        model.reset();self.assertEqual(len(backend.history),0)
        model.update_obs(packet())
        with self.assertRaisesRegex(RuntimeError,'native failure'):model.get_action()
        self.assertIsNone(model.instruction)

    def test_native_schedule_goal_depth_and_reset(self):
        class Policy:
            device='cpu'
            def reset(self):self.episode_idx=0;self.rgb_list=[]
            def step_no_infer(self,*args):self.episode_idx+=1;self.rgb_list.append(args[0])
            def s2_step(self,rgb,depth,pose,instruction,intrinsic,look_down=False):
                if not look_down:self.step_no_infer(rgb,depth,pose)
                return SimpleNamespace(output_action=None,output_latent=object())
        backend=NavDPBackend.__new__(NavDPBackend)
        backend.policy=Policy();backend.policy.model=SimpleNamespace(rope_deltas='stale')
        backend.plan_step_gap=4;backend.reset()
        calls=[]
        backend.predict_xy=lambda: calls.append((backend.goal_depth.copy(),backend.depth.copy())) or np.zeros((33,2))
        for i in range(7):
            obs=packet(depth=2+i);front=obs['vision']['front']
            backend.observe(front['color'],front['depth']);backend.generate('go');backend.advance()
        self.assertEqual(backend.last_s2_idx,7)
        np.testing.assert_array_equal(calls[5][0],np.full((24,32),2))
        np.testing.assert_array_equal(calls[5][1],np.full((24,32),7))
        np.testing.assert_array_equal(calls[6][0],np.full((24,32),8))
        backend.reset();self.assertIsNone(backend.output_latent);self.assertEqual(backend.last_s2_idx,-100)
        self.assertEqual(backend.policy.input_images,[])
        self.assertIsNone(backend.policy.model.rope_deltas)

    def test_deploy_import_is_light(self):
        module=importlib.import_module('LivinPolicyLab.policy.InternVLAN1NavDP.deploy')
        self.assertTrue(callable(module.eval_one_episode))


class DeployTests(unittest.TestCase):
    def test_entire_segment_and_stop_reach_environment(self):
        from LivinPolicyLab.policy.InternVLAN1NavDP.deploy import eval_one_episode
        path=continuous_result(np.column_stack((np.arange(33)*.05,np.zeros(33))))
        outputs=deque([path,{'trajectory':[],'stop':True}]);executed=[];calls=[]
        class Client:
            def call(self,func_name,**kwargs):
                calls.append(func_name)
                if func_name=='get_action':return outputs.popleft()
        env=SimpleNamespace(is_episode_end=lambda:bool(executed and executed[-1]['stop']),
                            get_obs=packet,take_action=executed.append)
        eval_one_episode(env,Client())
        self.assertEqual(executed,[path,{'trajectory':[],'stop':True}])
        self.assertEqual(executed[0],path)
        self.assertEqual(calls,['reset','update_obs','get_action','update_obs','get_action'])

    def test_deploy_propagates_model_failure(self):
        from LivinPolicyLab.policy.InternVLAN1NavDP.deploy import eval_one_episode
        def call(func_name,**kwargs):
            if func_name=='get_action':raise RuntimeError('native failure')
        env=SimpleNamespace(is_episode_end=lambda:False,get_obs=packet,
                            take_action=lambda _:self.fail('must not move after failure'))
        with self.assertRaisesRegex(RuntimeError,'native failure'):
            eval_one_episode(env,SimpleNamespace(call=call))


if __name__=='__main__':unittest.main()
