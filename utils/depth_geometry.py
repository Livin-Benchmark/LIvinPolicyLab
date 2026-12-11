"""Image-point navigation from the current RGB-D observation only.

Coordinates are meters in observation-time base_link (+x forward, +y left,
+z up, floor z=0). This is a planar local planner, not a scene NavMesh or a
persistent map. Coverage labels are diagnostic only; the planner blocks measured
obstacles, not unobserved cells. Invalid target depth remains an error.
"""

from dataclasses import asdict, dataclass
import heapq
import math
from numbers import Real

import numpy as np


class PlanningError(ValueError):
    def __init__(self, status, message, diagnostics=None):
        super().__init__(message)
        self.status = status
        self.diagnostics = diagnostics


@dataclass(frozen=True)
class GeometrySettings:
    cell_size_m: float = .1
    map_radius_m: float = 6.
    robot_radius_m: float = .35
    safety_margin_m: float = 0.0
    obstacle_min_height_m: float = .15
    robot_height_m: float = 1.5
    pixel_stride: int = 4
    max_hop_m: float = 1.5
    standoff_m: float = .7
    max_goal_snap_m: float = .75
    min_motion_m: float = .2

    @classmethod
    def from_config(cls, config=None):
        if config is not None and (not isinstance(config, dict) or set(config) - cls.__dataclass_fields__.keys()):
            raise ValueError('Unknown geometry setting')
        settings = cls(**(config or {}))
        for key, value in asdict(settings).items():
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError(f'geometry.{key} must be finite and numeric')
            if value < 0 or (value == 0 and key != 'safety_margin_m'):
                raise ValueError(f'geometry.{key} must be positive (safety_margin_m may be zero)')
        if type(settings.pixel_stride) is not int or not 1 <= settings.pixel_stride <= 16:
            raise ValueError('geometry.pixel_stride must be an integer from 1 to 16')
        if not .025 <= settings.cell_size_m <= .2 or not 1 <= settings.map_radius_m <= 10:
            raise ValueError('geometry requires cell_size_m in [0.025, 0.2] and map_radius_m in [1, 10]')
        if not settings.min_motion_m < settings.max_hop_m <= settings.map_radius_m:
            raise ValueError('geometry requires min_motion_m < max_hop_m <= map_radius_m')
        if not settings.obstacle_min_height_m < settings.robot_height_m:
            raise ValueError('geometry obstacle height must be below robot height')
        if settings.robot_radius_m + settings.safety_margin_m >= settings.map_radius_m:
            raise ValueError('geometry footprint exceeds local map')
        return settings


def camera_arrays(view):
    depth = np.asarray(view['depth'])
    intrinsic = np.asarray(view['intrinsic_matrix'], dtype=float)
    transform = np.asarray(view['camera_to_base'], dtype=float)
    if depth.ndim != 2 or depth.dtype != np.float32:
        raise ValueError('Geometry requires float32 HW metric depth')
    if (intrinsic.shape != (3, 3) or not np.isfinite(intrinsic).all()
            or intrinsic[0, 0] <= 0 or intrinsic[1, 1] <= 0
            or not np.allclose(intrinsic[2], [0, 0, 1])):
        raise ValueError('Invalid camera intrinsic_matrix')
    if (transform.shape != (4, 4) or not np.isfinite(transform).all()
            or not np.allclose(transform[3], [0, 0, 0, 1])
            or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-4)):
        raise ValueError('Invalid camera_to_base')
    return depth, intrinsic, transform


def project_pixels(pixels, depths, intrinsic, transform):
    rays = np.c_[pixels, np.ones(len(pixels))] @ np.linalg.inv(intrinsic).T
    points = rays * np.asarray(depths)[:, None]
    return points @ transform[:3, :3].T + transform[:3, 3]


def image_target(view, point):
    if (not isinstance(point, (list, tuple)) or len(point) != 2
            or any(isinstance(x, bool) or not isinstance(x, Real) or not math.isfinite(x) or not 0 <= x <= 1
                   for x in point)):
        raise PlanningError('invalid_point', 'point must be two finite normalized coordinates in [0, 1]')
    depth, intrinsic, transform = camera_arrays(view)
    height, width = depth.shape
    pixel = np.asarray(point) * [width - 1, height - 1]
    x, y = np.rint(pixel).astype(int)
    # Sample the selected pixel itself: an invalid anchor must not silently snap
    # through a depth discontinuity to an unrelated foreground/background surface.
    distance = float(depth[y, x])
    if not math.isfinite(distance) or distance <= 0:
        raise PlanningError('no_depth_near_anchor', 'Selected pixel has no valid metric depth; choose another point')
    target = project_pixels([pixel], [distance], intrinsic, transform)[0]
    return target, dict(selected_pixel=pixel.tolist(), selected_depth_m=distance,
                        target_base_xyz=target.tolist())


class LocalGrid:
    def __init__(self, settings):
        self.settings = settings
        self.half = math.ceil(settings.map_radius_m / settings.cell_size_m)
        self.size = 2 * self.half + 1
        self.free = np.zeros((self.size, self.size), dtype=bool)
        self.occupied = self.free.copy()
        self.walkable = None
        self.views = []
        self.coverage_labels = None
        self.coverage_diagnostics = {}

    def cells(self, xy):
        return np.floor(np.asarray(xy) / self.settings.cell_size_m + .5).astype(int) + self.half

    def xy(self, cells):
        return (np.asarray(cells) - self.half) * self.settings.cell_size_m

    def mark(self, grid, xy):
        cells = self.cells(xy)
        inside = np.all((cells >= 0) & (cells < self.size), axis=1)
        cells = cells[inside]
        grid[cells[:, 1], cells[:, 0]] = True

    def add_view(self, view):
        self.views.append(view)
        self.coverage_labels = None
        settings = self.settings
        depth, intrinsic, transform = camera_arrays(view)
        v, u = np.mgrid[0:depth.shape[0]:settings.pixel_stride, 0:depth.shape[1]:settings.pixel_stride]
        distances = depth[v, u]
        valid = np.isfinite(distances) & (distances > 0)
        points = project_pixels(np.c_[u[valid], v[valid]], distances[valid], intrinsic, transform)
        camera = transform[:3, 3]
        obstacles = ((points[:, 2] > settings.obstacle_min_height_m)
                     & (points[:, 2] < settings.robot_height_m))
        self.mark(self.occupied, points[obstacles, :2])
        # Carve only the observed part of each ray within the robot's height
        # band, stopping before its endpoint. Never carve invalid or infinite rays.
        for start in range(0, len(points), 1024):
            ends = points[start:start + 1024]
            lengths = np.linalg.norm(ends[:, :2] - camera[:2], axis=1)
            # Limit work for far observations while preserving the ray direction.
            fractions = np.minimum(1., (2 * settings.map_radius_m) / np.maximum(lengths, 1e-6))
            steps = max(2, math.ceil(min(float(lengths.max(initial=0)), 2 * settings.map_radius_m)
                                     / (settings.cell_size_m / 2)) + 1)
            t = np.linspace(0, 1, steps)[None, :] * fractions[:, None]
            xyz = camera + t[:, :, None] * (ends - camera)[:, None, :]
            valid_ray = ((xyz[:, :, 2] >= settings.obstacle_min_height_m)
                         & (xyz[:, :, 2] <= settings.robot_height_m)
                         & ((1 - t) * lengths[:, None] > settings.cell_size_m))
            self.mark(self.free, xyz[:, :, :2][valid_ray])
        # Floor hits provide direct free-space evidence at their endpoint.
        ground = (np.abs(points[:, 2]) <= settings.obstacle_min_height_m)
        self.mark(self.free, points[ground, :2])

    def refine_coverage(self):
        """Resolve ray-raster gaps only when full-resolution depth proves free space."""
        if self.coverage_labels is not None:
            return self
        from .depth_visibility import classify_coverage
        labels = np.full(self.free.shape, 'observed_free', dtype='<U24')
        labels[self.occupied] = 'obstacle'
        y, x = np.nonzero(~self.free & ~self.occupied)
        if self.views and len(x):
            evidence = classify_coverage(self.xy(np.c_[x, y]), self.views, self.settings)
            labels[y, x] = evidence
            repaired = evidence == 'sampling_gap'
            self.free[y[repaired], x[repaired]] = True
        elif len(x):
            labels[y, x] = 'outside_fov'
        self.coverage_labels = labels
        names, counts = np.unique(labels, return_counts=True)
        self.coverage_diagnostics = dict(zip(names.tolist(), counts.tolist()))
        return self

    def finish(self):
        settings = self.settings
        # Unknown cells are not obstacles. Preserve free/coverage evidence for
        # diagnostics, but inflate only measured obstacle cells for planning.
        blocked = self.occupied
        padding = math.ceil((settings.robot_radius_m + settings.safety_margin_m) / settings.cell_size_m)
        padded = np.pad(blocked, padding, constant_values=True)
        inflated = np.zeros_like(blocked)
        for dy in range(-padding, padding + 1):
            for dx in range(-padding, padding + 1):
                if math.hypot(dx, dy) * settings.cell_size_m <= settings.robot_radius_m + settings.safety_margin_m:
                    inflated |= padded[padding + dy:padding + dy + self.size,
                                       padding + dx:padding + dx + self.size]
        self.walkable = ~inflated
        return self

    def route(self, target):
        start = (self.half, self.half)
        if not self.walkable[start[1], start[0]]:
            raise PlanningError('start_blocked', 'Measured obstacle within robot clearance at the start')
        y, x = np.nonzero(self.walkable)
        cells = np.c_[x, y]
        distance = np.linalg.norm(self.xy(cells) - target, axis=1)
        candidates = cells[distance <= self.settings.max_goal_snap_m]
        if not len(candidates):
            raise PlanningError('no_reachable_point_near_anchor', 'No obstacle-clear goal near the selected point')
        goal = tuple(candidates[np.argmin(np.linalg.norm(self.xy(candidates) - target, axis=1))])
        queue = [(math.dist(start, goal), 0., start)]
        costs, parents = {start: 0.}, {}
        while queue:
            _, cost, cell = heapq.heappop(queue)
            if cost != costs[cell]:
                continue
            if cell == goal:
                path = [cell]
                while cell != start:
                    cell = parents[cell]
                    path.append(cell)
                return self.xy(path[::-1])
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                nx, ny = cell[0] + dx, cell[1] + dy
                if not (0 <= nx < self.size and 0 <= ny < self.size and self.walkable[ny, nx]):
                    continue
                if dx and dy and not (self.walkable[cell[1], nx] and self.walkable[ny, cell[0]]):
                    continue
                next_cost = cost + math.hypot(dx, dy)
                if next_cost < costs.get((nx, ny), math.inf):
                    costs[nx, ny], parents[nx, ny] = next_cost, cell
                    heapq.heappush(queue, (next_cost + math.dist((nx, ny), goal), next_cost, (nx, ny)))
        raise PlanningError('navigation_blocked', 'No path avoiding measured obstacles within the local map')


def plan_visual_point(vision, view, point, settings):
    if view not in vision:
        raise PlanningError('invalid_view', 'Select a view from the latest observation')
    target, details = image_target(vision[view], point)
    goal = target[:2].copy()
    distance = float(np.linalg.norm(goal))
    # A surface above floor height is approached with a standoff. A floor point
    # is a positional goal. No target labels or simulator geometry are consulted.
    if target[2] > settings.obstacle_min_height_m:
        goal *= max(0., distance - settings.standoff_m) / max(distance, 1e-6)
    if np.linalg.norm(goal) < settings.min_motion_m:
        raise PlanningError('target_too_close', 'Selected target is already within the local approach distance')
    if np.linalg.norm(goal) > settings.map_radius_m - settings.robot_radius_m - settings.safety_margin_m:
        raise PlanningError('target_outside_local_map', 'Choose a closer visible point for this local hop')
    grid = LocalGrid(settings)
    for camera in vision.values():
        grid.add_view(camera)
    grid.finish()
    try:
        route = grid.route(goal)
    except PlanningError as exc:
        grid.refine_coverage()  # Diagnostic only; not used by the planner.
        exc.diagnostics = dict(grid_coverage=grid.coverage_diagnostics,
                               note='Counts cover the current local map, not only the requested path')
        raise
    # Bound the actual path length, including detours. Return control to the
    # agent with new RGB after one hop; never blindly traverse an entire room.
    segment_lengths = np.linalg.norm(np.diff(route, axis=0), axis=1)
    cumulative = np.r_[0., np.cumsum(segment_lengths)]
    path = route[cumulative <= settings.max_hop_m]
    if len(path) < 2 or np.linalg.norm(path[-1]) < settings.min_motion_m:
        raise PlanningError('no_meaningful_motion', 'No useful hop fits within the configured limits')
    headings = np.arctan2(np.diff(path, axis=0)[:, 1], np.diff(path, axis=0)[:, 0])
    trajectory = np.c_[path[1:], headings].tolist()
    details.update(trajectory=trajectory, planned_path_m=float(cumulative[-1]),
                   hop_path_m=float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()),
                   local_goal_base_xy=route[-1].tolist(), partial_hop=len(path) < len(route),
                   backend='online_depth_grid_astar', clearance_policy='measured_obstacles_only')
    return details
