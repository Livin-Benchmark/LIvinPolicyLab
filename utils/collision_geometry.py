"""Privileged, bounded collision-grid A* executor; no camera depth required."""
import math
import numpy as np
from .depth_geometry import LocalGrid, PlanningError


def merge_collinear_poses(trajectory):
    """Remove only redundant XY/yaw knots; preserve arc-length interpolation."""
    poses = np.vstack(([0., 0., 0.], trajectory))
    poses[:, 2] = np.unwrap(poses[:, 2])
    selected = [0]
    for i in range(1, len(poses)-1):
        a, b, c = poses[selected[-1]], poses[i], poses[i+1]
        left, right = np.linalg.norm(b[:2]-a[:2]), np.linalg.norm(c[:2]-b[:2])
        if left <= 1e-12 or right <= 1e-12:
            selected.append(i)  # Rotation barriers must survive.
            continue
        interpolated = a + left/(left+right)*(c-a)
        if not np.allclose(b, interpolated, atol=1e-10, rtol=0):
            selected.append(i)
    selected.append(len(poses)-1)
    return poses[selected[1:]].tolist()


class CollisionGrid(LocalGrid):
    def __init__(self, settings, snapshot):
        super().__init__(settings)
        occupied = np.asarray(snapshot['occupied'], dtype=bool)
        if occupied.shape != self.occupied.shape:
            raise ValueError('Collision snapshot dimensions differ from planner grid')
        self.occupied = occupied.copy()
        self.diagnostics = snapshot.get('diagnostics', {})
        radius = settings.robot_radius_m + settings.safety_margin_m
        cell = settings.cell_size_m
        # Distance to the occupied cell square, not only its centre. This is
        # disk inflation by radius; the cell itself already has finite area.
        pad = math.ceil(radius / cell + .5)
        padded = np.pad(occupied, pad, constant_values=False)
        inflated = np.zeros_like(occupied)
        for dy in range(-pad, pad + 1):
            for dx in range(-pad, pad + 1):
                distance = math.hypot(max(abs(dx)-.5, 0), max(abs(dy)-.5, 0))*cell
                if distance <= radius + 1e-9:
                    inflated |= padded[pad+dy:pad+dy+self.size, pad+dx:pad+dx+self.size]
        y, x = np.indices(occupied.shape)
        # Keep the complete robot disk and endpoint cells inside the 3 m query.
        inside = np.hypot(x-self.half, y-self.half)*cell <= settings.map_radius_m-radius-cell/math.sqrt(2)
        self.free = ~occupied & inside
        self.walkable = ~inflated & inside

    def _clearances(self, points, centers=None):
        """Distances to cell rectangles, not exact physical collision surfaces."""
        if centers is None:
            rows, cols = np.nonzero(self.occupied)
            centers = self.xy(np.column_stack((cols, rows)))
        if not len(centers):
            return np.full(len(points), np.inf)
        values = []
        # Bound temporary allocations even for a densely occupied 3 cm grid.
        for start in range(0, len(points), 16):
            delta = np.maximum(np.abs(points[start:start+16, None, :] - centers)
                               - self.settings.cell_size_m / 2, 0.)
            values.extend(np.sqrt(np.square(delta).sum(axis=2)).min(axis=1))
        return np.asarray(values)

    def clearance(self, xy):
        """Return conservative cell-area clearance for a finite base-frame XY."""
        point = np.asarray(xy, dtype=float)
        if point.shape != (2,) or not np.isfinite(point).all():
            raise PlanningError('invalid_target', 'Clearance query must be finite XY')
        return float(self._clearances(point[None, :])[0])

    def segment_walkable(self, start, end):
        """Check every closed grid cell touched by a segment, including corners."""
        start, end = np.asarray(start, float), np.asarray(end, float)
        if (start.shape != (2,) or end.shape != (2,)
                or not np.isfinite([start, end]).all()):
            raise ValueError('Segment endpoints must be finite XY')
        cell = self.settings.cell_size_m
        a, b = start / cell + self.half, end / cell + self.half
        lo = np.ceil(np.minimum(a, b) - .5 - 1e-9).astype(int)
        hi = np.floor(np.maximum(a, b) + .5 + 1e-9).astype(int)
        if np.any(lo < 0) or np.any(hi >= self.size):
            return False
        y, x = np.mgrid[lo[1]:hi[1]+1, lo[0]:hi[0]+1]
        centers = np.column_stack((x.ravel(), y.ravel()))
        enter, leave = np.zeros(len(centers)), np.ones(len(centers))
        hit = np.ones(len(centers), bool)
        for axis in range(2):
            delta = b[axis] - a[axis]
            lower, upper = centers[:, axis] - .5, centers[:, axis] + .5
            if abs(delta) < 1e-12:
                hit &= (a[axis] >= lower-1e-9) & (a[axis] <= upper+1e-9)
            else:
                t0, t1 = (lower-a[axis])/delta, (upper-a[axis])/delta
                enter = np.maximum(enter, np.minimum(t0, t1))
                leave = np.minimum(leave, np.maximum(t0, t1))
        hit &= enter <= leave + 1e-9
        return bool(self.walkable[centers[hit, 1], centers[hit, 0]].all())

    def simplify_path(self, path):
        """Retain the farthest visible vertex using the unchanged inflated grid."""
        path = np.asarray(path, float)
        if path.ndim != 2 or path.shape[1] != 2 or not len(path) or not np.isfinite(path).all():
            raise ValueError('Path must contain finite XY points')
        selected, index = [0], 0
        while index < len(path)-1:
            for end in range(len(path)-1, index, -1):
                if self.segment_walkable(path[index], path[end]):
                    selected.append(end)
                    index = end
                    break
            else:
                raise PlanningError('navigation_blocked', 'Path crosses a blocked grid cell')
        return path[selected]

    def plan(self, xy, yaw=None, *, max_path_m=None, simplify=False, merge_collinear=False):
        target = np.asarray(xy, dtype=float)
        if target.shape != (2,) or not np.isfinite(target).all():
            raise PlanningError('invalid_target', 'Target must be finite XY')
        if np.linalg.norm(target) > self.settings.map_radius_m-self.settings.robot_radius_m:
            raise PlanningError('target_outside_local_map', 'Target is outside the local collision horizon')
        route = self.route(target)
        # Do not turn a blocked target into an unrelated, distant waypoint.
        if np.linalg.norm(route[-1]-target) > self.settings.cell_size_m/math.sqrt(2)+1e-6:
            raise PlanningError('target_blocked', 'Target is inside inflated collision geometry')
        length = np.r_[0., np.cumsum(np.linalg.norm(np.diff(route, axis=0), axis=1))]
        path = route if max_path_m is None else route[length <= max_path_m]
        dense_count = len(path)
        partial_hop = len(path) < len(route)
        hop_path_m = float(length[len(path)-1])
        if simplify:
            path = self.simplify_path(path)
        if len(path) == 1:
            if np.linalg.norm(target) > self.settings.cell_size_m/math.sqrt(2):
                raise PlanningError('no_meaningful_motion', 'No local path fits the hop budget')
            trajectory = [[0., 0., float(yaw or 0.)]]
        else:
            angles = np.arctan2(np.diff(path, axis=0)[:, 1], np.diff(path, axis=0)[:, 0])
            if yaw is not None and not partial_hop:
                angles[-1] = yaw
            trajectory = np.c_[path[1:], angles].tolist()
        if merge_collinear:
            trajectory = merge_collinear_poses(trajectory)
        return dict(trajectory=trajectory, backend='local_collision_geometry_astar',
                    privileged_geometry=True, query_radius_m=self.settings.map_radius_m,
                    inflation_m=self.settings.robot_radius_m+self.settings.safety_margin_m,
                    planned_path_m=float(length[-1]), hop_path_m=hop_path_m,
                    execution_path_m=float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()),
                    dense_point_count=dense_count-1, trajectory_point_count=len(trajectory),
                    path_simplified=bool(simplify),
                    collinear_poses_merged=bool(merge_collinear),
                    partial_hop=partial_hop, local_goal_base_xy=route[-1].tolist(),
                    diagnostics=self.diagnostics)


def plan_visual_collision(task_env, vision, view, point, settings):
    if (view not in vision or not isinstance(point, (list, tuple)) or len(point)!=2
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0<=v<=1 for v in point)):
        raise PlanningError('invalid_point', 'Select normalized XY in a current camera view')
    camera = vision[view]
    h, w = camera['color'].shape[:2]
    pixel = np.asarray(point)*[w-1, h-1]
    ray = np.linalg.solve(camera['intrinsic_matrix'], [*pixel, 1.])
    transform = camera['camera_to_base']
    origin = transform[:3, 3]
    direction = transform[:3, :3] @ ray
    target = task_env.raycast_local_collision(origin, direction, settings.map_radius_m)
    if target is None:
        raise PlanningError('no_local_surface', 'Selected ray has no collision surface within the local radius')
    target = np.asarray(target)
    goal = target[:2].copy()
    distance = np.linalg.norm(goal)
    if target[2] > settings.obstacle_min_height_m:
        goal *= max(0., distance-settings.standoff_m)/max(distance, 1e-6)
    if np.linalg.norm(goal) < settings.min_motion_m:
        raise PlanningError('target_too_close', 'Selected surface is too close')
    grid = CollisionGrid(settings, task_env.get_local_collision_grid(settings))
    try:
        result = grid.plan(goal, max_path_m=settings.max_hop_m)
    except PlanningError as exc:
        exc.diagnostics = dict(target_base_xyz=target.tolist(), local_goal_base_xy=goal.tolist(),
                               backend="local_collision_geometry_astar", **grid.diagnostics)
        raise
    result.update(selected_pixel=pixel.tolist(), target_base_xyz=target.tolist())
    return result
