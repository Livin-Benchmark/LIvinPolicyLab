import unittest
import numpy as np
from LivinPolicyLab.utils.collision_geometry import CollisionGrid, merge_collinear_poses
from LivinPolicyLab.utils.depth_geometry import GeometrySettings


class SparsePathTests(unittest.TestCase):
    def test_collinear_preserves_xy_and_heading_at_every_arc_position(self):
        dense = [[.03, 0, .5], [.06, 0, .5], [.09, 0, .5], [.12, .03, 1.],
                 [.15, .06, 1.5], [.18, .09, 2.]]
        sparse = merge_collinear_poses(dense)
        self.assertLess(len(sparse), len(dense))
        def sample(points):
            p = np.vstack(([0, 0, 0], points))
            arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1))]
            return np.array([np.interp(np.linspace(0, arc[-1], 1001), arc, p[:, i]) for i in range(3)])
        np.testing.assert_allclose(sample(dense), sample(sparse), atol=1e-12)
        rotation = [[0, 0, .5], [.03, 0, .5], [.06, 0, .5]]
        self.assertEqual(merge_collinear_poses(rotation)[0], rotation[0])

    def grid(self):
        settings = GeometrySettings(cell_size_m=.03, map_radius_m=3., robot_radius_m=.175)
        return CollisionGrid(settings, {'occupied': np.zeros((201, 201), bool)})

    def test_straight_and_hop_keep_endpoint_budget_and_yaw(self):
        g = self.grid()
        dense = g.plan([2.4, 0], yaw=1.2, max_path_m=1.5)
        sparse = g.plan([2.4, 0], yaw=1.2, max_path_m=1.5, simplify=True)
        self.assertEqual(len(sparse['trajectory']), 1)
        np.testing.assert_allclose(sparse['trajectory'][-1], dense['trajectory'][-1])
        self.assertEqual(sparse['hop_path_m'], dense['hop_path_m'])
        self.assertTrue(sparse['partial_hop'])
        complete = g.plan([1.2, 0], yaw=1.2, simplify=True)
        self.assertAlmostEqual(complete['trajectory'][-1][2], 1.2)
        self.assertFalse(complete['partial_hop'])

    def test_closed_cell_corner_and_boundary_are_blocked(self):
        g = self.grid()
        g.walkable[100, 101] = False
        self.assertFalse(g.segment_walkable([0, 0], [.03, .03]))
        self.assertFalse(g.segment_walkable([0, .015], [.06, .015]))
        self.assertFalse(g.segment_walkable([0, 0], [.06, 0]))
        self.assertTrue(g.segment_walkable([0, .03], [.06, .03]))
        self.assertFalse(g.segment_walkable([0, 0], [4, 0]))

    def test_detour_preserves_obstacle_avoidance(self):
        g = self.grid()
        occupied = g.occupied.copy()
        occupied[90:111, 130] = True
        g = CollisionGrid(g.settings, {'occupied': occupied})
        dense = g.plan([1.8, 0])
        sparse = g.plan([1.8, 0], simplify=True)
        self.assertGreater(len(sparse['trajectory']), 1)
        self.assertLess(len(sparse['trajectory']), len(dense['trajectory']))
        path = np.vstack(([0, 0], np.asarray(sparse['trajectory'])[:, :2]))
        # Independently densely sample each retained segment and verify both
        # footprint clearance from occupied cell rectangles and walkable cells.
        for a, b in zip(path, path[1:]):
            p = a + np.linspace(0, 1, 2001)[:, None] * (b-a)
            self.assertGreaterEqual(g._clearances(p).min(), g.settings.robot_radius_m)
            cells = g.cells(p)
            self.assertTrue(g.walkable[cells[:, 1], cells[:, 0]].all())
        np.testing.assert_allclose(path[-1], np.asarray(dense['trajectory'])[-1, :2])
        self.assertLessEqual(sparse['execution_path_m'], dense['execution_path_m'])


if __name__ == '__main__':
    unittest.main()
