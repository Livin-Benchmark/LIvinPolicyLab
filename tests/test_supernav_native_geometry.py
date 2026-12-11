"""Native algorithm reuse, calibrated geometry and effective MCP parameters."""
import asyncio
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from LivinPolicyLab.policy.SuperNav.native_geometry import upstream, image_metadata, native_xyz, local_xyz, GridPathfinder
from LivinPolicyLab.policy.SuperNav.native_skills import prepare_snapshot, SKILLS
from LivinPolicyLab.policy.SuperNav.livin_mcp import build_server
from LivinPolicyLab.utils.collision_geometry import CollisionGrid
from LivinPolicyLab.utils.depth_geometry import GeometrySettings

SOURCE = Path(__file__).resolve().parents[1]/'.model-sources/SuperNav'


class NativeGeometryTests(unittest.TestCase):
    def test_physical_step_stops_at_execution_boundary(self):
        from LivinPolicyLab.policy.SuperNav.native_geometry import PhysicalBackend
        settings = GeometrySettings(map_radius_m=3., cell_size_m=.1)
        sample = {'occupied': np.zeros((61, 61), bool)}
        for event, distance, status, steps in [('collision_reobserve', 1., 'blocked', 1),
                ('action_horizon', 1., 'en_route', 1), ('segment_complete', .03, 'blocked', 0),
                ('segment_complete', 1., 'blocked', 1)]:
            with self.subTest(event=event, distance=distance):
                bridge = Mock(geometry=settings, merge_collinear_path=False)
                bridge.task_env.get_local_collision_grid.return_value = sample
                bridge.execute.return_value = {'terminal': False}
                bridge.last_execution_event = dict(event=event, action_end_base_xy=[0., 0.],
                    action_end_base_yaw=0., action_control_steps=1)
                backend = PhysicalBackend(bridge, None, GridPathfinder(CollisionGrid(settings, sample)))
                result = backend.navigate_step('livin', dict(goal=native_xyz([distance, 0., 0.]),
                                                            goal_radius=.01, max_steps=4))
                self.assertEqual((result['nav_status'], result['steps_executed']), (status, steps))
                self.assertEqual(bridge.execute.call_count, steps)
                bridge.task_env.get_local_collision_grid.assert_not_called()

    def test_turn_uses_native_atomic_decomposition_and_explicit_tolerance(self):
        from LivinPolicyLab.policy.SuperNav.native_geometry import turn
        from env.trajectory_executor.action_limits import ActionLimits
        calls=[]
        settings=GeometrySettings(map_radius_m=3.,cell_size_m=.1,robot_radius_m=.175,safety_margin_m=0.)
        def execute(trajectory, *, action_limits):
            calls.append((trajectory,action_limits))
            return dict(terminal=False,execution_event='segment_complete')
        bridge=SimpleNamespace(geometry=settings,native_turn_tolerance_degrees=1.,action_limits=ActionLimits(),
            task_env=SimpleNamespace(get_local_collision_grid=lambda settings: {'occupied':np.zeros((61,61),bool)}),execute=execute)
        result=turn(bridge,dict(action='turn_left',degrees=23),SOURCE)
        self.assertEqual(result['steps_executed'],3)
        self.assertEqual(len(calls),3)
        for trajectory,limits in calls:
            self.assertAlmostEqual(trajectory[0][2],np.deg2rad(10))
            self.assertAlmostEqual(limits.yaw_tolerance_rad,np.deg2rad(1))


    def test_complete_upstream_handler_runs_over_geometry_backend(self):
        from LivinPolicyLab.policy.SuperNav.bridge import LivinBridge
        from env.trajectory_executor.action_limits import ActionLimits
        class Environment:
            def __init__(self):self.position=np.zeros(2);self.ended=False
            def is_episode_end(self):return self.ended
            def get_obs(self):
                camera=dict(color=np.zeros((48,64,3),np.uint8),
                    intrinsic_matrix=np.array([[32.,0.,31.5],[0.,32.,23.5],[0.,0.,1.]]),
                    camera_to_base=np.array([[0.,0.,1.,0.],[-1.,0.,0.,0.],[0.,-1.,0.,1.],[0.,0.,0.,1.]]))
                return dict(instruction='Approach the visible surface',vision={v:camera for v in ('front','right','back','left')})
            def raycast_local_collision(self,origin,direction,radius):
                if direction[0]<=0:return None
                hit=np.asarray(origin)+np.asarray(direction)*(2.-self.position[0]-origin[0])/direction[0]
                return hit.tolist() if np.linalg.norm(hit[:2])<=radius else None
            def get_local_collision_grid(self,settings):
                half=int(np.ceil(settings.map_radius_m/settings.cell_size_m));occupied=np.zeros((half*2+1,half*2+1),bool)
                column=int(round((2.-self.position[0])/settings.cell_size_m))+half
                if 0<=column<len(occupied):occupied[:,column]=True
                return {'occupied':occupied}
            def take_action(self,action,**kwargs):
                if action['stop']:self.ended=True;return {'event':'stop_complete'}
                end=np.array(action['trajectory'][-1]);xy=end[:2]*.8;self.position+=xy
                return dict(event='segment_complete',action_end_base_xy=xy.tolist(),action_end_base_yaw=end[2],
                            action_control_steps=40,displacement_m=float(np.linalg.norm(xy)))
        with tempfile.TemporaryDirectory() as root:
            env=Environment();bridge=LivinBridge(env,
                geometry=dict(map_radius_m=3.,cell_size_m=.1,robot_radius_m=.175,safety_margin_m=0.,max_hop_m=.4),
                native_geometry_source=SOURCE,trace_path=Path(root)/'trace.jsonl',action_limits=ActionLimits())
            env.get_local_collision_grid = Mock(wraps=env.get_local_collision_grid)
            captures = []
            observe = bridge.observe
            def capture():
                observation = observe()
                captures.append(observation)
                return observation
            bridge.observe = capture
            bridge.execute = Mock(wraps=bridge.execute)
            try:
                bridge.handle('GET','/observation',None)
                code,result=bridge.handle('POST','/native_visual_point',dict(view='front',point=[.5,.5],image_ref='obs-0001:front',
                    goal_radius=.5,standoff_m=.7,search_radius=.1,max_steps=200,horizon_m=10000.,geo_based_executor=True))
                self.assertEqual(code,200)
                self.assertEqual(result['status'],'reached_visual_point')
                self.assertTrue(result['overlay_png'])
                self.assertEqual(len(result['images']),4)
                self.assertGreater(result['steps_executed'],1)
                self.assertEqual(result['steps_executed'], bridge.execute.call_count)
                self.assertEqual(env.get_local_collision_grid.call_count, bridge.execute.call_count)
                self.assertEqual(len(captures), 1 + bridge.execute.call_count)
                self.assertEqual({key: result[key] for key in captures[-1]}, captures[-1])
                self.assertEqual(result['distance_to_visual_target'],result['_debug']['selected_candidate']['target_distance_m'])
                self.assertLess(result['distance_to_visual_target'],2.-env.position[0])
            finally:bridge.close()

    def test_calibrated_projection_matches_direct_camera_projection(self):
        native = upstream(SOURCE)
        k = np.array([[91., 2., 67.], [0., 83., 44.], [0., 0., 1.]])
        transform = np.array([[0.,0.,1.,.12],[-1.,0.,0.,.05],[0.,-1.,0.,1.2],[0.,0.,0.,1.]])
        camera = dict(color=np.zeros((96,128,3),np.uint8), intrinsic_matrix=k, camera_to_base=transform)
        meta = image_metadata(camera, None, 3., '/unused', 'front', 1)
        for x,y,z in [(0.,0.,2.),(63.5,47.5,.8),(100.,80.,1.2)]:
            expected = transform[:3,3]+transform[:3,:3]@np.linalg.solve(k,[x,y,1.])*z
            actual = local_xyz(native._unproject_pixel(meta,x,y,z))
            np.testing.assert_allclose(actual,expected,atol=3e-7)

    def test_native_sampling_uses_identical_lazy_and_dense_depth(self):
        native = upstream(SOURCE)
        camera = dict(color=np.zeros((96,128,3),np.uint8), intrinsic_matrix=np.array([[64.,0.,63.5],[0.,64.,47.5],[0.,0.,1.]]),camera_to_base=np.eye(4))
        calls=[]
        def raycast(origin, direction, radius):
            calls.append(1)
            return np.asarray(direction)*2./direction[2]
        meta=image_metadata(camera,SimpleNamespace(raycast_local_collision=raycast),3.,'/unused','front',1)
        anchor=native._parse_visual_anchor(dict(point=[.45,.55],search_radius=.18),meta)
        lazy=native._world_hint_records_from_anchor(image_meta=meta,anchor=anchor)
        dense=native._world_hint_records_from_anchor(image_meta=dict(meta,depth=np.full((96,128),2.,np.float32)),anchor=anchor)
        self.assertEqual(len(lazy),5)
        for a,b in zip(lazy,dense):
            np.testing.assert_array_equal(a['hint'],b['hint'])
            self.assertEqual(a['sample_px'],b['sample_px'])
            self.assertEqual(a['depth_m'],b['depth_m'])
        self.assertLess(len(calls),96*128)

    def test_native_candidates_find_reachable_side_standoff(self):
        native=upstream(SOURCE)
        settings=GeometrySettings(map_radius_m=3.,cell_size_m=.1,robot_radius_m=.175,safety_margin_m=0.)
        occupied=np.zeros((61,61),bool);occupied[30,43]=True
        grid=CollisionGrid(settings,{'occupied':occupied});finder=GridPathfinder(grid)
        target=native_xyz([2.,0.,.8])
        candidates=[native._validate_candidate(point=p,hint=h,current_position=np.zeros(3),
            pathfinder=finder,horizon_m=10000.,standoff_m=.7,goal_radius=.5)
            for p,h in native._candidate_points_for_hint(hint=target,current_position=np.zeros(3),standoff_m=.7)]
        viable=[r for r in candidates if r.get('reachable')]
        best=min(viable,key=lambda r:(r['score'],r['geodesic_distance']))
        selected=local_xyz(best['snapped'])
        self.assertGreater(abs(selected[1]),.2)
        path=finder.shortest_path(np.zeros(3),best['snapped'])
        for point in path.points:
            cell=grid.cells(np.array([local_xyz(point)[:2]]))[0]
            self.assertTrue(grid.walkable[cell[1],cell[0]])


class NativeMCPParameterTests(unittest.IsolatedAsyncioTestCase):
    async def test_native_schema_and_default_override_forwarding(self):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import threading
        calls=[]
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args):pass
            def do_GET(self):
                self.send_response(200);self.end_headers();self.wfile.write(json.dumps(dict(view_refs={'front':'obs-0001:front'})).encode())
            def do_POST(self):
                calls.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
                body=dict(ok=False,status='no_depth_near_anchor',view_refs={'front':'obs-0001:front'},_debug={'secret_candidate':[1,2,3]})
                if self.path == '/stop':body=dict(closed=True,terminal=False,instruction='Next stage')
                if self.path == '/native_turn':body=dict(execution_event='segment_complete',steps_executed=1)
                self.send_response(200);self.end_headers();self.wfile.write(json.dumps(body).encode())
        http=ThreadingHTTPServer(('127.0.0.1',0),Handler);threading.Thread(target=http.serve_forever,daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as root:
                snapshot=prepare_snapshot(SOURCE,root)
                server=build_server(http.server_port,skill_snapshot=snapshot.snapshot_root)
                for skill in SKILLS:await server.call_tool('read_navigation_skill',{'path':skill+'/SKILL.md'})
                await server.call_tool('hab_init_scene',{})
                from mcp.server.fastmcp.exceptions import ToolError
                with self.assertRaisesRegex(ToolError, 'image_ref does not match the latest observation for view'):
                    await server.call_tool('hab_visual_point_navigate', dict(view='front',
                        point=[.5,.5], image_ref='obs-0000:front'))
                self.assertFalse(calls)
                schemas={t.name:t.inputSchema for t in await server.list_tools()}
                properties=schemas['hab_visual_point_navigate']['properties']
                self.assertEqual(properties['goal_radius']['default'],.5)
                self.assertEqual(properties['max_steps']['default'],200)
                self.assertEqual(schemas['hab_turn']['properties']['degrees']['default'],10)
                await server.call_tool('hab_visual_point_navigate',dict(view='front',point=[.5,.5]))
                await server.call_tool('hab_visual_point_navigate',dict(view='front',point=[.5,.5],
                    standoff_m=.9,goal_radius=.2,search_radius=.16,max_steps=7,horizon_m=2.))
                self.assertEqual(calls[0]['goal_radius'],.5)
                self.assertEqual(calls[0]['standoff_m'],.7)
                for key,value in dict(standoff_m=.9,goal_radius=.2,search_radius=.16,max_steps=7,horizon_m=2.).items():
                    self.assertEqual(calls[1][key],value)
                self.assertTrue(calls[0]['geo_based_executor'])
                redacted=await server.call_tool('hab_visual_point_navigate',dict(view='front',point=[.5,.5]))
                self.assertNotIn('secret_candidate',str(redacted))
                await server.call_tool('hab_turn',dict(direction='left'))
                self.assertEqual(calls[-1]['action'],'turn_left')
                self.assertEqual(calls[-1]['degrees'],10)
                closed=await server.call_tool('hab_close_session',dict(outcome='blocked',reason='No reachable route'))
                self.assertEqual(calls[-1]['outcome'],'blocked')
                self.assertIn('Next stage',str(closed))
                self.assertIn('terminal_claim',str(closed))
        finally:
            http.shutdown();http.server_close()
