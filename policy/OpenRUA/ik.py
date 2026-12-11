"""Use GR00T's native BodyIKSolver with measured lower-body joints locked."""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

SIDES = ("left", "right")
ARM_SUFFIXES = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
HAND_SUFFIXES = ("thumb_0", "thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1")
ARM_NAMES = {side: [f"{side}_{joint}_joint" for joint in ARM_SUFFIXES] for side in SIDES}
HAND_NAMES = {side: [f"{side}_hand_{joint}_joint" for joint in HAND_SUFFIXES] for side in SIDES}
# Upstream G1GripperInverseKinematicsSolver middle-finger closure synergy.
CLOSED = {"left": np.array([0., .7, .7, -1., -1.5, -1., -1.5]),
          "right": np.array([0., -.7, -.7, 1., 1.5, 1., 1.5])}


def transform(pose):
    result = np.eye(4)
    result[:3, :3] = Rotation.from_quat(pose["quaternion"], scalar_first=True).as_matrix()
    result[:3, 3] = pose["position"]
    return result


class G1IK:
    def __init__(self, source):
        source = Path(source).resolve()
        if not (source / "decoupled_wbc").is_dir():
            raise FileNotFoundError(f"GR00T-WBC source missing: {source}")
        sys.path.insert(0, str(source))
        from decoupled_wbc.control.robot_model.instantiation.g1 import instantiate_g1_robot_model
        self.robot = instantiate_g1_robot_model()

    def solve(self, proprioception, poses):
        from decoupled_wbc.control.robot_model.robot_model import ReducedRobotModel
        from decoupled_wbc.control.teleop.solver.body.body_ik_solver import BodyIKSolver
        from decoupled_wbc.control.teleop.solver.body.body_ik_solver_settings import BodyIKSolverSettings
        measured = dict(zip(proprioception["joint_names"], proprioception["joint_positions"]))
        q = self.robot.q_zero.copy()
        for name in self.robot.joint_names:
            q[self.robot.dof_index(name)] = measured[name]
        # buildReducedModel uses q0 for locked-joint transforms, not fixed_values.
        self.robot.pinocchio_wrapper.q0[:] = q
        active = ARM_NAMES["left"] + ARM_NAMES["right"]
        reduced = ReducedRobotModel(self.robot, [n for n in self.robot.joint_names if n not in active])
        solver = BodyIKSolver(BodyIKSolverSettings())
        solver.register_robot(reduced)
        solver.configuration.q = reduced.clip_configuration(reduced.full_to_reduced_configuration(q))
        solver.configuration.update()
        for task in solver.tasks.values():
            task.set_target_from_configuration(solver.configuration)
        root_from_episode = np.linalg.inv(transform(proprioception["root_pose"]))
        targets = {f"{side}_wrist_yaw_link": root_from_episode @ transform(
            poses.get(side, proprioception["wrists"][side])) for side in SIDES}
        result = solver(targets)
        return {name: float(result[reduced.dof_index(name)]) for name in active}
