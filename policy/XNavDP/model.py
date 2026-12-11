"""RGB-D PointNav with native embodiment and odometry-guided diffusion."""
from LivinPolicyLab.utils.pointnav import PointNavModel
from .output import select_output


class Model(PointNavModel):
    required_inputs = ('rgb', 'depth', 'pointgoal', 'odometry')

    def create_backend(self, config):
        from .backend import NativeBackend
        return NativeBackend(config)

    def select_action(self, prediction, inputs):
        return select_output(prediction['trajectory'],
                             self.config.get('prefix_distance_m', .3),
                             self.config.get('prefix_yaw_degrees', 15.))
