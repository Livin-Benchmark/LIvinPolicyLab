"""Explain planar coverage gaps using the original calibrated depth images.

This is evidence at sampled heights, not a full-body collision certificate. Only
points strictly in front of a valid conservative 2x2 depth patch establish free
space; missing depth, points behind surfaces and out-of-frustum points do not.
"""
import numpy as np

from .depth_geometry import camera_arrays


def classify_coverage(xy, views, settings):
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    labels = np.full(len(xy), 'outside_fov', dtype='<U24')
    heights = np.linspace(settings.obstacle_min_height_m, settings.robot_height_m,
                          max(2, int(np.ceil((settings.robot_height_m - settings.obstacle_min_height_m)
                                             / settings.cell_size_m)) + 1))
    cameras = [camera_arrays(v) for v in views]
    for begin in range(0, len(xy), 1024):
        points = np.empty((len(xy[begin:begin+1024]), len(heights), 3))
        points[:, :, :2] = xy[begin:begin+1024, None, :]
        points[:, :, 2] = heights
        shape = points.shape[:2]
        points = points.reshape(-1, 3)
        seen = np.zeros(len(points), dtype=bool)
        free = seen.copy()
        behind = seen.copy()
        surface = seen.copy()
        for depth, intrinsic, transform in cameras:
            camera = (points - transform[:3, 3]) @ transform[:3, :3]
            z = camera[:, 2]
            uvw = camera @ intrinsic.T
            uv = uvw[:, :2] / np.where(z > 0, z, 1)[:, None]
            h, w = depth.shape
            inside = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < w-1) & (uv[:, 1] >= 0) & (uv[:, 1] < h-1)
            seen |= inside
            idx = np.flatnonzero(inside)
            u, v = np.floor(uv[idx]).astype(int).T
            patch = np.stack([depth[v, u], depth[v, u+1], depth[v+1, u], depth[v+1, u+1]], axis=1)
            ok = np.all(np.isfinite(patch) & (patch > 0), axis=1)
            idx = idx[ok]
            distance = patch[ok].min(axis=1)
            delta = distance - z[idx]
            free[idx] |= delta > settings.cell_size_m
            behind[idx] |= delta < -settings.cell_size_m
            surface[idx] |= np.abs(delta) <= settings.cell_size_m
        # A valid observation from any camera takes precedence over missing data
        # in other cameras. Measured obstacle endpoints remain authoritative in
        # the caller; no depth discontinuity is interpolated across.
        result = np.full(shape[0], 'outside_fov', dtype='<U24')
        result[seen.reshape(shape).any(axis=1)] = 'invalid_depth'
        result[surface.reshape(shape).any(axis=1)] = 'surface_band'
        result[behind.reshape(shape).any(axis=1)] = 'occluded'
        result[free.reshape(shape).any(axis=1)] = 'sampling_gap'
        labels[begin:begin+shape[0]] = result
    return labels


def save_coverage_snapshot(vision, trace_path, reason):
    """Keep the first complete observation per failure category for later replay."""
    from pathlib import Path
    folder = Path(trace_path).parent / 'coverage_snapshots'
    folder.mkdir(parents=True, exist_ok=True)
    name = ''.join(c if c.isalnum() or c == '_' else '_' for c in reason)
    target = folder / f'{name}.npz'
    if not target.exists():
        arrays = {f'{view}__{field}': value for view, data in vision.items()
                  for field, value in data.items()
                  if field in ('depth', 'intrinsic_matrix', 'camera_to_base', 'color')}
        np.savez_compressed(target, **arrays)
    return str(target)
