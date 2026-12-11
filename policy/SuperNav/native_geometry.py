"""Run upstream visual-point navigation unchanged over Livin geometry/physics.

Only camera/coordinate, NavigationPathfinder and navigate_step backend interfaces
are implemented here. Anchor parsing, depth sampling, candidate generation,
validation, ranking, self-checks and result construction execute upstream code.
"""
import base64
import heapq
import importlib
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

from LivinPolicyLab.utils.collision_geometry import CollisionGrid
from LivinPolicyLab.utils.depth_geometry import PlanningError
from LivinPolicyLab.utils.process_data import encode_image_bit


def upstream(source):
    source = Path(source).resolve()
    recipe = json.loads((source/'configs/methods/geo-based-executor.json').read_text())
    os.environ.update(recipe['mcp']['environment'])
    if str(source/'src') not in sys.path:
        sys.path.insert(0, str(source/'src'))
    module = importlib.import_module('supernav.methods.navigation.oracle_local_nav.visual_point')
    if not Path(module.__file__).resolve().is_relative_to(source):
        raise RuntimeError('Loaded SuperNav does not match configured source checkout')
    return module


def native_xyz(value):
    x, y, z = value
    return np.array([x, z, -y], dtype=np.float32)


def local_xyz(value):
    x, y, z = value
    return np.array([x, -z, y], dtype=float)


class CollisionDepth(np.ndarray):
    """Exact lazy ray-depth image: upstream requests its own sampling windows.

Every requested pixel is queried once. No copied sampling radius or approximation
to upstream median/trim logic. Pixels outside requested windows are never used.
"""
    def __new__(cls, camera, env, radius):
        shape = camera['color'].shape[:2]
        obj = np.full(shape, np.nan, dtype=np.float32).view(cls)
        obj.known = np.zeros(shape, bool)
        obj.camera, obj.env, obj.radius = camera, env, radius
        obj.inverse = np.linalg.inv(camera['intrinsic_matrix'])
        return obj

    def __getitem__(self, key):
        if not (isinstance(key, tuple) and len(key) == 2 and all(isinstance(k, slice) for k in key)):
            raise TypeError('Upstream depth access changed; expected a rectangular sampling window')
        transform = self.camera['camera_to_base']
        for y in range(*key[0].indices(self.shape[0])):
            for x in range(*key[1].indices(self.shape[1])):
                if self.known[y, x]:
                    continue
                ray = self.inverse @ [x, y, 1.]
                hit = self.env.raycast_local_collision(transform[:3, 3], transform[:3, :3] @ ray, self.radius)
                if hit is not None:
                    depth = (np.linalg.solve(transform[:3, :3], np.asarray(hit)-transform[:3, 3]))[2]
                    np.ndarray.__setitem__(self, (y, x), depth)
                self.known[y, x] = True
        return np.ndarray.__getitem__(self, key).view(np.ndarray)


def image_metadata(camera, env, radius, path, view, sequence):
    height, width = camera['color'].shape[:2]
    inverse = np.linalg.inv(camera['intrinsic_matrix'])
    transform = camera['camera_to_base']
    fx = float(camera['intrinsic_matrix'][0, 0])
    cx, cy = (width-1)/2, (height-1)/2
    # Express actual K^-1 in the upstream camera basis. This also handles
    # principal-point offsets, unequal fx/fy and skew without assuming Habitat K.
    return dict(width=width, height=height, hfov=math.degrees(2*math.atan(width/(2*fx))),
        camera_position=native_xyz(transform[:3, 3]),
        camera_right=native_xyz(transform[:3, :3] @ inverse[:, 0] * fx),
        camera_up=native_xyz(-transform[:3, :3] @ inverse[:, 1] * fx),
        camera_forward=native_xyz(transform[:3, :3] @ inverse @ [cx, cy, 1.]),
        depth=CollisionDepth(camera, env, radius), path=str(path), direction=view, capture_seq=sequence)


class GridPathfinder:
    """Implement the native pathfinder protocol with the existing collision grid."""
    is_loaded = True

    def __init__(self, grid):
        self.grid = grid
        y, x = np.nonzero(grid.walkable)
        self.cells, self.xy = np.c_[x, y], grid.xy(np.c_[x, y])
        self.costs, self.parents = {}, {}
        start = (grid.half, grid.half)
        if not grid.walkable[start[1], start[0]]:
            return
        self.costs[start] = 0.
        queue = [(0., start)]
        while queue:
            cost, cell = heapq.heappop(queue)
            if cost != self.costs[cell]:
                continue
            for dx, dy in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)):
                nx, ny = cell[0]+dx, cell[1]+dy
                if not (0 <= nx < grid.size and 0 <= ny < grid.size and grid.walkable[ny,nx]):
                    continue
                if dx and dy and not (grid.walkable[cell[1],nx] and grid.walkable[ny,cell[0]]):
                    continue
                new_cost = cost + math.hypot(dx,dy)*grid.settings.cell_size_m
                if new_cost < self.costs.get((nx,ny), math.inf):
                    self.costs[nx,ny], self.parents[nx,ny] = new_cost, cell
                    heapq.heappush(queue, (new_cost,(nx,ny)))

    def snap_point(self, point):
        if not len(self.cells):
            return np.full(3, np.nan)
        target = local_xyz(point)[:2]
        index = int(np.argmin(np.linalg.norm(self.xy-target, axis=1)))
        return native_xyz([*self.xy[index], 0.])

    def shortest_path(self, start, end):
        from habitat_contract.navigation import NavigationPath
        if np.linalg.norm(local_xyz(start)[:2]) > 1e-5:
            raise ValueError('Candidate planning must use the observation-time origin')
        cell = tuple(self.grid.cells(np.array([local_xyz(end)[:2]]))[0])
        if cell not in self.costs:
            return None
        path, current = [cell], cell
        while current in self.parents:
            current = self.parents[current]
            path.append(current)
        points = [native_xyz([*p,0.]).tolist() for p in self.grid.xy(path[::-1])]
        return NavigationPath(self.costs[cell], points)


class PhysicalBackend:
    def __init__(self, bridge, session, pathfinder):
        self.bridge, self.session, self.pathfinder = bridge, session, pathfinder
        self.pose = np.zeros(3)  # XY/yaw relative to this tool's source observation.
        self.last_result = None
        self.control_steps = 0

    def navigation_session(self, session_id):
        return self.session

    def navigation_pathfinder(self, session):
        return self.pathfinder

    def agent_position(self, session):
        return native_xyz([*self.pose[:2], 0.])

    def navigate_step(self, session_id, payload):
        goal = local_xyz(payload['goal'])[:2]
        count, status = 0, 'en_route'
        for _ in range(payload['max_steps']):
            if np.linalg.norm(goal-self.pose[:2]) <= payload['goal_radius']:
                status = 'reached'
                break
            c, s = math.cos(self.pose[2]), math.sin(self.pose[2])
            rotation = np.array([[c,-s],[s,c]])
            relative_goal = rotation.T @ (goal-self.pose[:2])
            grid = self.pathfinder.grid if self.last_result is None else CollisionGrid(
                self.bridge.geometry, self.bridge.task_env.get_local_collision_grid(self.bridge.geometry))
            try:
                plan = grid.plan(relative_goal, max_path_m=self.bridge.geometry.max_hop_m,
                                 merge_collinear=getattr(self.bridge, 'merge_collinear_path', False))
            except PlanningError as exc:
                status = 'blocked'
                self.blocked_reason = exc.status
                break
            if np.allclose(plan['trajectory'], 0., rtol=0.):
                status, self.blocked_reason = 'blocked', 'below_grid_resolution'
                break
            self.last_result = self.bridge.execute(plan['trajectory'], observation_only=True)
            event = self.bridge.last_execution_event
            if event.get('action_end_base_xy') is None or event.get('action_end_base_yaw') is None:
                raise RuntimeError('Physical backend requires measured action-relative pose feedback')
            self.pose[:2] += rotation @ np.asarray(event['action_end_base_xy'])
            self.pose[2] += event['action_end_base_yaw']
            self.control_steps += event['action_control_steps']
            count += 1
            if self.last_result.get('terminal'):
                status = 'blocked'
                break
            if event['event'] != 'segment_complete':
                if event['event'] in ('collision_reobserve', 'action_no_progress'):
                    status, self.blocked_reason = 'blocked', event['event']
                break
            if np.allclose([*event['action_end_base_xy'], event['action_end_base_yaw']], 0., rtol=0.):
                status, self.blocked_reason = 'blocked', 'no_measured_motion'
                break
        if status != 'blocked' and np.linalg.norm(goal-self.pose[:2]) <= payload['goal_radius']:
            status = 'reached'
        return dict(nav_status=status, steps_executed=count,
                    metrics=dict(agent_state=dict(position=self.agent_position(self.session).tolist())))


def navigate(bridge, payload, source, artifact_dir):
    native = upstream(source)
    artifact_dir = Path(artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    view = payload['view']
    if view not in bridge.vision:
        raise ValueError('Invalid view')
    current_ref = f'{bridge.observation_id}:{view}'
    frame = artifact_dir / (current_ref.replace(':','_')+'.jpg')
    frame.write_bytes(encode_image_bit(bridge.vision[view]['color']))
    meta = image_metadata(bridge.vision[view], bridge.task_env, bridge.geometry.map_radius_m,
                          frame, view, bridge.observation_count)
    session = SimpleNamespace(session_id='livin', last_visual_image_refs={current_ref:meta},
                              latest_visual_capture_seq=bridge.observation_count)
    grid = CollisionGrid(bridge.geometry, bridge.task_env.get_local_collision_grid(bridge.geometry))
    backend = PhysicalBackend(bridge, session, GridPathfinder(grid))
    request = dict(payload, output_dir=str(artifact_dir), geo_based_executor=True)
    result = native.navigate_visual_point(backend, session.session_id, request)
    # Keep complete native diagnostics for auditing; upstream projection on the
    # MCP side removes private coordinates and paths before model consumption.
    from .bridge import write_json
    write_json(artifact_dir / (current_ref.replace(':','_')+'_native.json'), result)
    overlay = result.pop('overlay_image', None)
    if overlay:
        result['overlay_png'] = base64.b64encode(Path(overlay).read_bytes()).decode('ascii')
    observation = backend.last_result if backend.last_result is not None else bridge.observe()
    result.update(observation)
    result['physical_execution'] = dict(control_steps=backend.control_steps,
        backend='livin_collision_grid_g1', step_unit='local_path_execution', geometry_query_radius_m=bridge.geometry.map_radius_m,
        execution_event=bridge.last_execution_event['event'] if backend.last_result is not None else None,
        blocked_reason=getattr(backend, 'blocked_reason', None))
    return result


def turn(bridge, payload, source):
    upstream(source)
    from dataclasses import replace
    from supernav.backends.habitat.simulator.motion import HabitatAdapterNavigationMixin
    from supernav.backends.habitat.simulator.payload import SimulatorPayloadMixin
    action = payload['action']
    if action not in ('turn_left', 'turn_right'):
        raise ValueError('Native turn requires a left or right turn action')
    count = HabitatAdapterNavigationMixin._resolve_n_steps(SimulatorPayloadMixin(), action, payload)
    embodiment = json.loads((Path(source)/'data/embodiments/habitat-default.json').read_text())
    amount = embodiment['action_space'][action]['amount']
    tolerance = bridge.native_turn_tolerance_degrees
    if tolerance is None or not 0 < tolerance < amount:
        raise ValueError('Explicit physical turn tolerance must be positive and smaller than the native turn increment')
    limits = replace(bridge.action_limits, yaw_tolerance_rad=math.radians(tolerance))
    taken, result = 0, None
    for _ in range(count):
        grid = CollisionGrid(bridge.geometry, bridge.task_env.get_local_collision_grid(bridge.geometry))
        try:
            grid.plan([0.,0.])
        except PlanningError as exc:
            result = dict(bridge.observe(), collided=True, physical_blocked_reason=exc.status)
            break
        result = bridge.execute([[0.,0.,math.radians(amount)*(1 if action == 'turn_left' else -1)]], action_limits=limits)
        taken += 1
        if result.get('terminal') or result.get('execution_event') != 'segment_complete':
            break
    return dict(result, action=action, steps_executed=taken, requested_atomic_steps=count)
