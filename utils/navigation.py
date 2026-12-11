"""Provisional VLN boundary; keep benchmark field changes in this module/config."""

from collections.abc import Mapping

import numpy as np


class ObservationReader:
    """Select the two native model inputs from a redundant, decoded observation."""

    def __init__(self, fields):
        if not isinstance(fields, Mapping) or set(fields) != {"rgb", "instruction"}:
            raise ValueError("observation_fields must map rgb and instruction to key paths")
        self.fields = {}
        for name, path in fields.items():
            if (
                not isinstance(path, (list, tuple))
                or not path
                or any(not isinstance(key, str) or not key for key in path)
            ):
                raise ValueError(f"observation_fields.{name} must be a nonempty list of keys")
            self.fields[name] = tuple(path)

    def read(self, obs):
        selected = {}
        for name, path in self.fields.items():
            value = obs
            for key in path:
                if not isinstance(value, Mapping) or key not in value:
                    raise ValueError(f"missing {name} at observation path {'.'.join(path)}")
                value = value[key]
            selected[name] = value
        rgb, instruction = selected["rgb"], selected["instruction"]
        if (
            not isinstance(rgb, np.ndarray)
            or rgb.dtype != np.uint8
            or rgb.ndim != 3
            or rgb.shape[2] != 3
            or min(rgb.shape[:2]) == 0
        ):
            raise ValueError(
                "rgb must be a decoded nonempty uint8 HWC RGB array; "
                "encoded RGB must use the transport's vision camera fields"
            )
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("instruction must be a nonempty string")
        # Own the image: msgpack arrays may be read-only and models retain history.
        return rgb.copy(), instruction


def navigation_result(points=(), *, stop=False):
    """Return trajectory/STOP in the fixed base_link frame at observation time.

    trajectory contains cumulative [forward m, left m, CCW yaw rad] poses,
    with no time coordinate. The coordinate frame is shared by all policies
    and is not repeated as a result field.
    """
    if not isinstance(stop, bool):
        raise ValueError("stop must be a bool")
    array = np.asarray(points, dtype=np.float64)
    if stop:
        if array.size:
            raise ValueError("STOP must not carry a trajectory")
        trajectory = []
    else:
        if array.ndim != 2 or array.shape[1] != 3 or not len(array):
            raise ValueError("trajectory must be a nonempty (N, 3) array")
        if not np.isfinite(array).all():
            raise ValueError("trajectory must contain only finite numbers")
        trajectory = array.tolist()
    return {"trajectory": trajectory, "stop": stop}


def discrete_action_result(action, *, forward_step_m, turn_angle_rad):
    """One selected discrete navigation action, expressed as a geometric endpoint."""
    if action == "stop":
        return navigation_result(stop=True)
    points = {
        "forward": [forward_step_m, 0.0, 0.0],
        "left": [0.0, 0.0, turn_angle_rad],
        "right": [0.0, 0.0, -turn_angle_rad],
    }
    if action not in points:
        raise ValueError(f"unknown native action: {action!r}")
    return navigation_result([points[action]])


def first_pose_result(waypoints):
    """Accepted LightNav geometric selection; see policy/LightNav/README.md."""
    array = np.asarray(waypoints, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 3 or not len(array):
        raise ValueError("native waypoints must have nonempty shape (H, 3)")
    if not np.isfinite(array).all():
        raise ValueError("native waypoints must be finite")
    # Native LightNav decoder has already normalized its STOP codes to zeros.
    for pose in array:
        if np.any(pose != 0):
            return navigation_result([pose])
    return navigation_result(stop=True)
