"""Standalone pretrained NavDP PointNav; no language-conditioned System 2."""
import numpy as np

from LivinPolicyLab.utils.pointnav import PointNavModel
from .output import select_output


class Model(PointNavModel):
    required_inputs = ('rgb', 'depth', 'pointgoal', 'camera_to_base')

    def create_backend(self, config):
        from .backend import NativeBackend
        return NativeBackend(config)

    def select_action(self, prediction, inputs):
        camera_flu_to_base = inputs['camera_to_base'].copy()
        camera_flu_to_base[:3, :3] = camera_flu_to_base[:3, :3] @ np.array(
            [[0., -1., 0.], [0., 0., -1.], [1., 0., 0.]])
        return select_output(prediction['trajectory'], camera_flu_to_base, {
            'min_translation_m': self.config.get('prefix_distance_m', .3),
            'min_rotation_deg': self.config.get('prefix_yaw_degrees', 15.)})['action']
