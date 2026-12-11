"""Policy-owned camera input contract, shared by the service and benchmark.

This module has no model or simulator dependencies. Returned configurations own
their containers and are safe to serialize in HELLO_ACK and run snapshots.
"""

from collections.abc import Mapping
import math
from numbers import Real
import re

import numpy as np

CAMERA_FIELDS = ("color", "depth", "intrinsic_matrix", "camera_to_base")
DEPTH_DEFAULTS = dict(min_depth=0.0, max_depth=10.0, out_of_range="clip", normalize_depth=False)


def depth_config(config=None):
    if config is None:
        config = {}
    if not isinstance(config, Mapping) or set(config) - DEPTH_DEFAULTS.keys():
        raise ValueError("depth must be a mapping of min_depth, max_depth, out_of_range, normalize_depth")
    values = {**DEPTH_DEFAULTS, **config}
    for name in ("min_depth", "max_depth"):
        value = values[name]
        if (isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value)
                or not 0 <= value <= np.finfo(np.float32).max):
            raise ValueError(f"depth.{name} must be a finite nonnegative float32 distance in meters")
        values[name] = float(value)
    if np.float32(values["min_depth"]) >= np.float32(values["max_depth"]):
        raise ValueError("depth requires min_depth < max_depth at float32 precision")
    if values["out_of_range"] not in ("clip", "zero"):
        raise ValueError("depth.out_of_range must be 'clip' or 'zero'")
    if type(values["normalize_depth"]) is not bool:
        raise ValueError("depth.normalize_depth must be a boolean")
    return values


def validate_observations(observations):
    if (not isinstance(observations, Mapping)
            or "cameras" not in observations or set(observations) - {"cameras", "state", "task"}):
        raise ValueError("observations must contain a cameras mapping")
    cameras = observations["cameras"]
    if not isinstance(cameras, Mapping) or not cameras:
        raise ValueError("observations.cameras must be a nonempty mapping")
    result = {}
    for name, view in cameras.items():
        if not isinstance(name, str) or re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name) is None:
            raise ValueError(f"Invalid camera name: {name!r}")
        if not isinstance(view, Mapping) or set(view) - {"fields", "depth"}:
            raise ValueError(f"observations.cameras.{name} accepts only fields and depth")
        fields = view.get("fields")
        if (not isinstance(fields, (list, tuple)) or not fields
                or any(field not in CAMERA_FIELDS for field in fields)
                or len(set(fields)) != len(fields)):
            raise ValueError(f"{name}.fields must be distinct values from {CAMERA_FIELDS}")
        if not any(field in fields for field in ("color", "depth")):
            raise ValueError(f"{name}.fields must include color or depth")
        if "depth" in view and "depth" not in fields:
            raise ValueError(f"{name}.depth requires depth in fields")
        result[name] = {"fields": list(fields)}
        if "depth" in fields:
            result[name]["depth"] = depth_config(view.get("depth"))
    output = {"cameras": result}
    if "task" in observations:
        fields = observations["task"]
        if not isinstance(fields, (list, tuple)) or list(fields) not in ([], ['pointgoal']):
            raise ValueError("observations.task accepts only [pointgoal]")
        output["task"] = list(fields)
    if "state" in observations:
        state = observations["state"]
        if (not isinstance(state, (list, tuple)) or any(not isinstance(v, str) for v in state)
                or len(set(state)) != len(state)
                or set(state) - {"odometry", "g1"}):
            raise ValueError("observations.state accepts distinct odometry and g1 fields")
        output["state"] = list(state)
    return output


def policy_observations(config):
    """Resolve the new contract or legacy cameras + shared camera_fields."""
    if "observations" in config:
        if any(config.get(key) is not None for key in ("cameras", "camera_fields")):
            raise ValueError("Use observations or legacy cameras/camera_fields, not both")
        return validate_observations(config["observations"])
    names = config.get("cameras")
    if (not isinstance(names, (list, tuple)) or not names
            or any(not isinstance(name, str) for name in names) or len(set(names)) != len(names)):
        raise ValueError("Policy server did not declare valid cameras; configure observations in deploy.yml")
    fields = config.get("camera_fields", [])
    if not isinstance(fields, (list, tuple)):
        raise ValueError("Policy camera_fields must be a list or tuple")
    return validate_observations({"cameras": {name: {"fields": ["color", *fields]} for name in names}})
