"""Independent RGB-D NavDP adapter; configurable continuous prefix and native STOP."""
from collections import deque
from collections.abc import Mapping
import math
import numpy as np
from LivinPolicyLab.utils.navigation import ObservationReader, discrete_action_result, navigation_result
from LivinPolicyLab.utils.navigation_stages import NavigationStageModel


def validate_prefix_limits(distance, yaw_degrees):
    for name, value in [('prefix_distance_m', distance), ('prefix_yaw_degrees', yaw_degrees)]:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f'{name} must be a positive finite number')
    if yaw_degrees > 180:
        raise ValueError('prefix_yaw_degrees must not exceed 180')
    return float(distance), math.radians(yaw_degrees)


def continuous_result(xy, prefix_distance_m=0.3, prefix_yaw_degrees=15.0):
    """Shortest native prefix reaching endpoint displacement OR heading limit."""
    limits = validate_prefix_limits(prefix_distance_m, prefix_yaw_degrees)
    return _continuous_result(xy, *limits)


def _continuous_result(xy, distance_limit, yaw_limit):
    xy = np.asarray(xy, dtype=np.float64)
    if xy.shape != (33, 2) or not np.isfinite(xy).all():
        raise ValueError('NavDP must return all 33 finite cumulative XY points')
    if not np.allclose(xy[0], 0, atol=1e-8, rtol=0):
        raise ValueError('Native trajectory must begin at origin')
    points, previous, yaw = [], np.zeros(2), 0.0
    for index, point in enumerate(xy):
        delta = point - previous
        if np.linalg.norm(delta) > 1e-8:
            yaw = math.atan2(delta[1], delta[0])
        points.append([float(point[0]), float(point[1]), yaw])
        previous = point
        # Native XY is cumulative base_link displacement from the observation
        # origin. Heading is relative to that same pose, not turn since last point.
        # Include the first crossing point without interpolation or resampling.
        if index and (np.linalg.norm(point) >= distance_limit or abs(yaw) >= yaw_limit):
            break
    return navigation_result(points)


def select(obs, path):
    value = obs
    for key in path:
        if not isinstance(value, Mapping) or key not in value:
            raise ValueError(f'missing observation {".".join(path)}')
        value = value[key]
    return value


def depth_array(value, rgb):
    if not isinstance(value, np.ndarray) or not np.issubdtype(value.dtype, np.floating):
        raise ValueError('depth must be a decoded floating array in meters')
    if value.ndim == 3 and value.shape[-1] == 1:
        value = value[..., 0]
    if value.shape != rgb.shape[:2] or not np.isfinite(value).all() or (value < 0).any():
        raise ValueError('depth must be aligned HxW, finite and nonnegative, in meters')
    return value.astype(np.float32, copy=True)


class Model(NavigationStageModel):
    def __init__(self, model_cfg, *, backend=None):
        if 'execution_points' in model_cfg:
            raise ValueError('execution_points was replaced by prefix_distance_m and prefix_yaw_degrees')
        self.prefix_limits = validate_prefix_limits(
            model_cfg.get('prefix_distance_m', 0.3), model_cfg.get('prefix_yaw_degrees', 15.0))
        self.reader = ObservationReader(model_cfg['observation_fields'])
        self.depth_path = model_cfg.get('depth_path', ['vision', 'front', 'depth'])
        self.down_rgb_path = model_cfg.get('look_down_rgb_path', ['vision', 'down', 'color'])
        self.down_depth_path = model_cfg.get('look_down_depth_path', ['vision', 'down', 'depth'])
        self.down_reader = ObservationReader({'rgb': self.down_rgb_path,
                                             'instruction': self.reader.fields['instruction']})
        if backend is None:
            from .backend import NavDPBackend
            backend = NavDPBackend(model_cfg)
        self.backend = backend
        self.reset()

    def reset(self):
        self.pending_actions = deque()
        self.instruction = None
        self.rgb = self.depth = self.down = None
        self.stopped = False
        self.backend.reset()

    def continue_stage(self, instruction):
        self.backend.continue_stage()
        self.pending_actions.clear()
        self.rgb = self.depth = self.down = None

    def update_obs(self, obs):
        if self.stopped:
            raise ValueError('episode has stopped; call reset first')
        rgb, instruction = self.reader.read(obs)
        depth = depth_array(select(obs, self.depth_path), rgb)
        if self.instruction is not None and instruction != self.instruction:
            raise ValueError('instruction changed within episode; reset first')
        try:
            select(obs, self.down_rgb_path)
        except ValueError:
            down = None
        else:
            down_rgb, _ = self.down_reader.read(obs)
            down = down_rgb, depth_array(select(obs, self.down_depth_path), down_rgb)
        # Retain every received front observation even if multiple updates arrive
        # before get_action. Like native step_no_infer, only RGB enters S2 history.
        if self.rgb is not None:
            self.backend.observe(self.rgb, self.depth)
            self.backend.advance()
        self.rgb, self.depth, self.down, self.instruction = rgb, depth, down, instruction

    def get_action(self):
        if self.stopped:
            raise ValueError('episode has stopped; call reset first')
        if self.rgb is None:
            raise ValueError('get_action requires fresh update_obs')
        rgb, depth, self.rgb, self.depth = self.rgb, self.depth, None, None
        try:
            self.backend.observe(rgb, depth)
            if not self.pending_actions:
                actions = self.backend.generate(self.instruction, self.down)
                if isinstance(actions, dict) and set(actions) == {'continuous_xy'}:
                    result = _continuous_result(actions['continuous_xy'], *self.prefix_limits)
                    self.backend.advance()
                    return result
                if not isinstance(actions, (list, tuple)) or not actions:
                    raise ValueError('Native S2 returned empty actions; not STOP')
                if any(type(a) is not int or a not in (0, 1, 2, 3) for a in actions):
                    raise ValueError(f'Unsupported native actions: {actions!r}')
                self.pending_actions.extend(actions)
            action = self.pending_actions.popleft()
            self.backend.advance()
            if action == 0:
                self.stopped = True
                self.pending_actions.clear()
            return discrete_action_result({0:'stop',1:'forward',2:'left',3:'right'}[action],
                                          forward_step_m=0.25, turn_angle_rad=math.radians(15))
        except Exception:
            self.reset()
            raise
