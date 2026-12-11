"""Native Qwen2.5-VL generation and streaming VGGT spatial memory."""
from pathlib import Path
import json
import numpy as np


def history_indices(length, num_history=8):
    if length < 1:
        raise ValueError('history must contain the current observation')
    if length - 1 <= num_history:
        return list(range(length))
    return np.linspace(0, length - 1, num_history + 1, dtype=int).tolist()


class JanusVLNBackend:
    def __init__(self, cfg):
        from .native import load_native
        self.native = load_native(cfg['source_path'])
        model_path = Path(cfg['model_path']).resolve()
        self.inference = self.native.JanusVLN_Inference(str(model_path))
        index = json.loads((model_path / 'model.safetensors.index.json').read_text())
        expected = set(self.inference.model.state_dict())
        provided = set(index['weight_map'])
        if expected != provided:
            raise ValueError(f'JanusVLN checkpoint keys differ: {len(expected - provided)} missing, '
                             f'{len(provided - expected)} unexpected')
        if any(p.is_meta for p in self.inference.model.parameters()):
            raise RuntimeError('JanusVLN has unmaterialized parameters')
        self.num_history = int(cfg.get('num_history', 8))
        if self.num_history < 0:
            raise ValueError('num_history must be nonnegative')
        self.reset()

    def reset(self):
        self.frames = []
        self.steps = 0
        self.last_text = None
        self.inference.model.past_key_values_vggt = None
        self.inference.model.rope_deltas = None

    def generate(self, rgb, instruction):
        import torch
        from PIL import Image
        self.frames.append(Image.fromarray(rgb).convert('RGB'))
        images = [self.frames[i] for i in history_indices(len(self.frames), self.num_history)]
        with torch.inference_mode():
            answers = self.inference.call_model(images, instruction, self.steps, gen_kwargs={})
        if not isinstance(answers, list) or len(answers) != 1:
            raise ValueError('JanusVLN expected one native answer')
        self.steps += 1
        self.last_text = answers[0]
        return self.last_text
