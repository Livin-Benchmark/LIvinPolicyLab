"""Shared PointNav input ownership and episode lifecycle, without model math."""
from collections.abc import Mapping
from copy import deepcopy

import numpy as np

from LivinPolicyLab.utils.navigation import navigation_result


class PointNavModel:
    required_inputs = ()

    def __init__(self, config, *, backend=None):
        fields = config.get('observation_fields', {})
        if set(fields) != set(self.required_inputs):
            raise ValueError(f'observation_fields must map {self.required_inputs}')
        if any(not isinstance(path, (tuple, list)) or not path or
               any(not isinstance(k, str) or not k for k in path) for path in fields.values()):
            raise ValueError('Observation mappings require nonempty key paths')
        self.fields = deepcopy(fields)
        self.config = dict(config)
        self.backend = backend if backend is not None else self.create_backend(config)
        self.reset()

    def reset(self):
        self.backend.reset()
        self.pending = None
        self.stopped = False

    def update_obs(self, obs):
        if self.stopped or self.pending is not None:
            raise ValueError('Reset after STOP; consume each observation before supplying another')
        if obs.get('task', {}).get('type') != 'pointnav':
            raise ValueError('PointNav task observation required')
        inputs = {}
        for name, path in self.fields.items():
            value = obs
            for key in path:
                if not isinstance(value, Mapping) or key not in value:
                    raise ValueError('Missing observation ' + '.'.join(path))
                value = value[key]
            inputs[name] = deepcopy(value)
        goal = np.asarray(inputs['pointgoal'], dtype=float)
        if goal.shape != (2,) or not np.isfinite(goal).all():
            raise ValueError('pointgoal requires finite [forward_m, left_m]')
        inputs['pointgoal'] = goal
        for name in ('rgb', 'left_rgb', 'right_rgb'):
            if name not in inputs:
                continue
            value = inputs[name]
            if (not isinstance(value, np.ndarray) or value.dtype != np.uint8 or value.ndim != 3
                    or value.shape[2] != 3 or min(value.shape[:2]) == 0):
                raise ValueError(name + ' must be decoded nonempty RGB uint8')
        if 'depth' in inputs:
            depth = inputs['depth']
            if (not isinstance(depth, np.ndarray) or depth.dtype.kind != 'f'
                    or depth.shape != inputs['rgb'].shape[:2] or not np.isfinite(depth).all()
                    or (depth < 0).any()):
                raise ValueError('depth must be aligned finite nonnegative metric depth')
        if 'camera_to_base' in inputs:
            matrix = np.asarray(inputs['camera_to_base'], dtype=float)
            if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
                    or not np.allclose(matrix[3], [0, 0, 0, 1])
                    or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-5)
                    or not np.isclose(np.linalg.det(matrix[:3, :3]), 1, atol=1e-5)):
                raise ValueError('camera_to_base must be a rigid OpenCV-to-base transform')
            inputs['camera_to_base'] = matrix
        if 'odometry' in inputs:
            odom = inputs['odometry']
            xy = np.asarray(odom['xy'], dtype=float)
            yaw = float(odom['yaw'])
            if xy.shape != (2,) or not np.isfinite(xy).all() or not np.isfinite(yaw):
                raise ValueError('Finite episode-relative XY/yaw odometry required')
        self.pending = inputs

    def get_action(self):
        if self.pending is None:
            raise ValueError('Fresh observation required')
        inputs, self.pending = self.pending, None
        prediction = self.backend.predict(inputs)
        action = self.select_action(prediction, inputs)
        action = navigation_result(action['trajectory'], stop=action['stop'])
        self.stopped = action['stop']
        return action
