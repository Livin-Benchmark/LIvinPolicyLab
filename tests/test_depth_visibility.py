"""Distinguish absent evidence from holes in the sampled ray grid."""
import unittest
import numpy as np
from LivinPolicyLab.utils.depth_geometry import GeometrySettings, LocalGrid
from LivinPolicyLab.utils.depth_visibility import classify_coverage


def camera(depth=2.):
    transform = np.eye(4)
    # Optical z forward -> base x forward; optical x right -> base -y.
    transform[:3, :3] = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]
    transform[:3, 3] = [0, 0, .8]
    return dict(depth=np.full((9, 9), depth, dtype=np.float32),
                intrinsic_matrix=np.array([[8., 0, 4], [0, 8., 4], [0, 0, 1.]]),
                camera_to_base=transform)


class VisibilityTests(unittest.TestCase):
    def test_categories(self):
        settings = GeometrySettings()
        labels = classify_coverage([[1, 0], [3, 0], [-1, 0], [2, 0]], [camera()], settings)
        self.assertEqual(labels.tolist(), ['sampling_gap', 'occluded', 'outside_fov', 'surface_band'])
        self.assertEqual(classify_coverage([[1, 0]], [camera(0)], settings).tolist(), ['invalid_depth'])
        self.assertEqual(classify_coverage([[1, 0]], [camera(float('nan'))], settings).tolist(), ['invalid_depth'])

    def test_second_view_can_supply_evidence(self):
        self.assertEqual(classify_coverage([[1, 0]], [camera(0), camera()], GeometrySettings()).tolist(),
                         ['sampling_gap'])

    def test_depth_discontinuity_uses_nearest_neighbor_surface(self):
        view = camera(4.)
        view['depth'][:, 4] = .5
        self.assertEqual(classify_coverage([[1, 0]], [view], GeometrySettings()).tolist(), ['occluded'])

    def test_refinement_never_erases_obstacle_or_opens_hidden_space(self):
        grid = LocalGrid(GeometrySettings())
        grid.add_view(camera())
        # Erase ray coverage to model a sampling hole; keep measured occupancy.
        grid.free[:] = False
        grid.mark(grid.occupied, [[1.2, 0.]])
        grid.refine_coverage()
        def at(xy):
            x, y = grid.cells(xy)
            return grid.free[y, x], grid.coverage_labels[y, x]
        self.assertEqual(at([1., 0]), (True, 'sampling_gap'))
        self.assertEqual(at([1.2, 0]), (False, 'obstacle'))
        self.assertEqual(at([3., 0]), (False, 'occluded'))
        self.assertEqual(at([-1., 0]), (False, 'outside_fov'))


if __name__ == '__main__':
    unittest.main()
