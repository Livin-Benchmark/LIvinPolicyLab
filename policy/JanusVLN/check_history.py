"""Real-weight ten-step history/cache and reset probe (synthetic RGB only)."""
import json
import numpy as np
import torch
from setup_policy_server import parse_args_and_config
from .backend import JanusVLNBackend, history_indices
from .model import ACTIONS


def main():
    cfg = parse_args_and_config()
    backend = JanusVLNBackend(cfg)
    native = backend.inference.model
    identity = id(native)
    for episode, count in [(0, 10), (1, 1)]:
        backend.reset()
        assert native.past_key_values_vggt is None and native.rope_deltas is None
        assert not backend.frames and backend.steps == 0
        for step in range(count):
            rgb = np.full((480, 640, 3), 80 + step, dtype=np.uint8)
            text = backend.generate(rgb, 'Move forward.')
            assert text in ACTIONS, repr(text)
            cache = native.past_key_values_vggt
            assert len(cache) == native.vggt.aggregator.depth
            frames = cache[0][0].shape[2]
            assert frames == step + 1, (frames, step)
            assert len(backend.frames) == step + 1
            print(json.dumps({'episode':episode, 'step':step, 'text':text,
                'sampled_indices':history_indices(len(backend.frames)),
                'cache_frames':frames, 'cache_layers':len(cache),
                'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30}), flush=True)
        assert id(backend.inference.model) == identity
    backend.reset()
    # Exercise the native first-eight/recent-48 eviction rule without allocating
    # fifty-six frames of real visual features or inventing navigation evidence.
    x = torch.arange(60).reshape(1, 1, 60, 1, 1)
    cache = native.kv_cache_vggt([[x,x]])
    expected = list(range(8)) + list(range(12,60))
    assert cache[0][0].flatten().tolist() == expected
    assert native.past_key_values_vggt is None
    print('PASS real history sampling, cache growth, reset, and native tensor eviction')


if __name__ == '__main__':
    main()
