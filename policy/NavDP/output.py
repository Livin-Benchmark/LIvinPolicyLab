"""NavDP-side conversion and prefix selection, independent of the executor."""
import math
import numpy as np


def select_output(native_trajectory, camera_flu_to_base, config):
    native = np.asarray(native_trajectory, dtype=float)
    transform = np.asarray(camera_flu_to_base, dtype=float)
    if native.ndim != 2 or native.shape[1] != 3 or not len(native) or not np.isfinite(native).all():
        raise ValueError('Expected a nonempty finite native XY-heading trajectory')
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError('Expected finite camera FLU to base transform')
    distance = float(config['min_translation_m'])
    rotation = math.radians(float(config['min_rotation_deg']))
    if not math.isfinite(distance) or distance <= 0 or not 0 < rotation <= math.pi:
        raise ValueError('Invalid prefix motion thresholds')
    rotation_matrix = transform[:3, :3]
    camera_heading = math.atan2(rotation_matrix[1, 0], rotation_matrix[0, 0])
    stationary = np.linalg.norm(native[:, :2], axis=1).max() <= 1e-8
    if stationary:
        # A camera offset must not manufacture translation for a native turn/hold.
        local = np.zeros((len(native), 2))
        headings = native[:, 2].copy()
    else:
        local = (np.column_stack((native[:, :2], np.zeros(len(native)))) @ rotation_matrix.T
                 + transform[:3, 3])[:, :2]
        headings = []
        previous = np.zeros(2)
        for i, point in enumerate(local):
            delta = point - previous
            if np.linalg.norm(delta) > 1e-8:
                heading = math.atan2(delta[1], delta[0])
            else:
                # Preserve an explicit angular action during a stationary interval.
                heading = camera_heading + native[i, 2]
            headings.append(heading)
            previous = point
        headings = np.asarray(headings)
    poses = np.column_stack((local, headings))
    displacement = np.linalg.norm(local, axis=1)
    angles = np.abs(np.arctan2(np.sin(headings), np.cos(headings)))
    hits = np.flatnonzero((displacement + 1e-9 >= distance) | (angles + 1e-9 >= rotation))
    count = int(hits[0] + 1) if len(hits) else len(poses)
    reached_translation = bool(displacement[count-1] + 1e-9 >= distance)
    reached_rotation = bool(angles[count-1] + 1e-9 >= rotation)
    return {
        'action': {'trajectory': poses[:count].tolist(), 'stop': False},
        'prefix_selection': {
            'points': count, 'translation_threshold_m': distance,
            'rotation_threshold_deg': math.degrees(rotation),
            'endpoint_distance_m': float(displacement[count-1]),
            'endpoint_rotation_deg': float(math.degrees(angles[count-1])),
            'translation_reached': reached_translation, 'rotation_reached': reached_rotation,
            'short_output_preserved': not len(hits), 'native_stationary_output': bool(stationary),
        },
    }
