"""Real-weight controlled SlowFast/history/reset probe; no navigation metrics.

Observe 66 frames so the native full-episode buffer grows beyond its initial
64-frame allocation. Probe the native agent directly at frames 1, 3 and 66,
including after synthetic STOP; the public policy remains terminal after STOP.
This is a state probe, not a robot rollout. Use the same config as service.
"""
import json
import numpy as np

from setup_policy_server import parse_args_and_config
from LivinPolicyLab.policy.LightNav.model import Model
from LivinPolicyLab.utils.navigation import first_pose_result


def main():
    config = parse_args_and_config()
    model = Model(config)
    agent = model.agent
    weights = agent.engine.bundle.model
    assert agent.slowfast, 'The official checkpoint must activate SlowFast history'
    assert agent.num_history_frames == 64
    assert agent.H == 10
    assert tuple(agent.engine.bundle.video_size) == (256, 448)
    agent.reset('Move forward.')
    for step in range(66):
        rgb = np.full((480, 640, 3), 60 + step, dtype=np.uint8)
        agent.observe(rgb)
        assert agent._history_frame_ids == list(range(step + 1))
        assert agent._buffer_len == step + 1
        if step in (0, 2, 65):
            waypoints, _, _ = agent.predict_waypoints('Move forward.', task_type='vlnce_traj')
            result = first_pose_result(waypoints)
            print(json.dumps({'controlled_history_probe': True, 'frame_count': step + 1,
                              'result': result, 'buffer_capacity': int(agent._sf_buffer.shape[0]),
                              'engine_cache_entries': len(agent.engine._vit_cache.cached_keys())}), flush=True)
    assert len(agent._history) == 66
    assert tuple(agent._get_video_tensor().shape) == (66, 3, 256, 448)
    assert agent._sf_buffer.shape[0] == 128
    stop_codes = agent.rvq.manifest['stop']['codes']
    stop_text = ''.join(f'<act_l{level}_{code}>' for level, code in enumerate(stop_codes))
    waypoints, _ = agent.decode_waypoints(stop_text)
    assert first_pose_result(waypoints) == {'trajectory': [], 'stop': True}
    try:
        agent.decode_waypoints('malformed output')
    except ValueError:
        pass
    else:
        raise AssertionError('Malformed native output must remain an error')
    for reset_number in range(2):
        model.reset()
        assert agent.engine.bundle.model is weights
        assert not agent._history and not agent._history_frame_ids
        assert agent._sf_buffer is None and agent._video_buffer is None
        assert agent._buffer_len == 0 and agent._next_frame_id == 0
        assert agent.video_size is None and model.instruction is None
        assert not agent._vit_cache.cached_keys()
        assert not agent.engine._vit_cache.cached_keys()
        assert not model.has_observation
        print(json.dumps({'reset': reset_number, 'weights_retained': True,
                          'history_cleared': True, 'caches_cleared': True}), flush=True)
    model.update_obs({'instruction': 'Turn left.', 'vision': {'front': {'color': rgb}}})
    assert agent._history_frame_ids == [0]
    result = model.get_action()
    print(json.dumps({'new_episode': True, 'frame_ids': agent._history_frame_ids,
                      'result': result}), flush=True)
    print('Native SlowFast growth, STOP/error decoding and consecutive reset passed.', flush=True)


if __name__ == '__main__':
    main()
