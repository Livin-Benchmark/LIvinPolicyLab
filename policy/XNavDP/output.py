"""Convert native base-frame XYZ to the benchmark's planar XY/yaw contract."""
import math
import numpy as np


def select_output(trajectory, distance=.3, yaw_degrees=15.):
    native = np.asarray(trajectory, dtype=float)
    if native.ndim != 2 or native.shape[1] != 3 or not len(native) or not np.isfinite(native).all():
        raise ValueError('Expected a nonempty finite native XYZ trajectory')
    angle = math.radians(float(yaw_degrees))
    distance = float(distance)
    if not math.isfinite(distance) or distance <= 0 or not 0 < angle <= math.pi:
        raise ValueError('Invalid prefix motion thresholds')
    # Upstream MPC consumes XY, not the third channel as a heading. Generate
    # tangents modulo pi, choosing the orientation nearest the previous heading
    # so a backward path remains backward rather than requesting a 180-degree turn.
    previous_xy, heading = np.zeros(2), 0.
    poses = []
    for point in native[:, :2]:
        delta = point - previous_xy
        if np.linalg.norm(delta) > 1e-8:
            tangent = math.atan2(delta[1], delta[0])
            change = math.atan2(math.sin(tangent - heading), math.cos(tangent - heading))
            if change > math.pi / 2:
                change -= math.pi
            elif change < -math.pi / 2:
                change += math.pi
            heading = math.atan2(math.sin(heading + change), math.cos(heading + change))
        poses.append([float(point[0]), float(point[1]), heading])
        previous_xy = point
        if np.linalg.norm(point) + 1e-9 >= distance or abs(heading) + 1e-9 >= angle:
            break
    # There is no native STOP, nor a native pure-yaw channel. Keep short/zero
    # outputs intact; benchmark arrival and small-action guards own termination.
    return {'trajectory': poses, 'stop': False}
