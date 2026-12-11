"""OmniNav Slowfast coordinate-conditioned fast branch, distinct from VLN."""
import math
import numpy as np

from LivinPolicyLab.utils.navigation import navigation_result
from LivinPolicyLab.utils.pointnav import PointNavModel


class Model(PointNavModel):
    required_inputs = ('rgb', 'left_rgb', 'right_rgb', 'pointgoal', 'odometry')

    def create_backend(self, config):
        from .backend import NativeBackend
        return NativeBackend(config)

    def select_action(self, prediction, inputs):
        points = np.asarray(prediction['waypoints'], dtype=float)
        headings = np.asarray(prediction['headings'], dtype=float)
        arrivals = np.asarray(prediction['arrivals'], dtype=float)
        if (points.shape != (5, 2) or headings.shape != (5,) or arrivals.shape != (5,)
                or not np.isfinite(np.r_[points.ravel(), headings, arrivals]).all()):
            raise ValueError('Expected five finite native waypoint/heading/arrival predictions')
        radius = float(np.linalg.norm(points[0])) * .3
        angle = float(headings[0])
        # Native get_result_fast selects the first polar action; arrival heads
        # are not used as STOP by this coordinate-conditioned fast branch.
        return navigation_result([[radius * math.cos(angle), radius * math.sin(angle), angle]])
