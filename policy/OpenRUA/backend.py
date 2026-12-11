"""Native RUA environment backend; only public benchmark observations/actions are used."""
import time
import numpy as np

from uni_robot_agent.services.environment.contracts import (
    ArmControlCapabilities, ArmDescription, ArmState, CameraDescription,
    EnvironmentDescription, EnvironmentState, JointTarget, Pose, RequestRejected, StepReceipt,
)
from uni_robot_agent.services.environment.snapshots import CameraFrame, CapturedObservation
from .ik import ARM_NAMES, HAND_NAMES, CLOSED, SIDES


class G1Backend:
    def __init__(self, transport, ik, episode_id, *, steps_per_command=5):
        if type(steps_per_command) is not int or not 1 <= steps_per_command <= 50:
            raise ValueError("steps_per_command must be 1..50")
        self.transport, self.ik, self.episode_id = transport, ik, episode_id
        self.steps_per_command = steps_per_command
        self.version = 0
        self.closed = False
        self.observation_uncertain = False
        self.observation = transport.observe()
        self.grippers = {side: self._opening(side) for side in SIDES}
        self.description = EnvironmentDescription(
            arms=[ArmDescription(name=side, control_frame="fixed episode frame: initial heading, floor z=0",
                                grasp_site_description=f"{side}_wrist_yaw_link origin (not fingertips)",
                                rotation_radius_m=.15, joint_names=ARM_NAMES[side],
                                joint_tracking_tolerance_rad=.1,
                                control=ArmControlCapabilities(commands=["pose", "joints"])) for side in SIDES],
            cameras=[CameraDescription(name=name) for name in self.observation["vision"]],
            control_frequency_hz=1. / self.g1["control_dt"],
            max_episode_steps=self.g1["control_budget"],
            metadata={"motion_execution": "stepwise", "control_steps_per_command": steps_per_command,
                      "coordinate_frame": "episode", "collision_checking": False,
                      "native_values": "3*N: current-base-frame x,y,yaw waypoints; 1: native base height in metres",
                      "base_height_bounds": self.g1.get("base_height_bounds")})

    @property
    def g1(self):
        return self.observation["state"]["g1"]

    def _opening(self, side):
        measured = dict(zip(self.g1["joint_names"], self.g1["joint_positions"]))
        q = np.array([measured[n] for n in HAND_NAMES[side]])
        return float(np.clip(1. - q @ CLOSED[side] / (CLOSED[side] @ CLOSED[side]), 0, 1))

    def read_state(self):
        if self.observation_uncertain:
            raise RequestRejected("Current state unavailable after uncertain action execution; cached observation is historical")
        measured = dict(zip(self.g1["joint_names"], self.g1["joint_positions"]))
        return EnvironmentState(
            arms={side: ArmState(control_pose=Pose(**self.g1["wrists"][side]),
                                 joints=[measured[n] for n in ARM_NAMES[side]],
                                 gripper=self._opening(side), gripper_command=self.grippers[side]) for side in SIDES},
            state_version=self.version, native_steps=self.g1["control_steps"],
            ended=bool(self.observation["ended"]),
            metadata={"episode_from_base": self.g1["episode_from_base"],
                      "navigation": self.g1.get("navigation_feedback")})

    def _check_targets(self, targets):
        limits = dict(zip(self.g1["joint_names"], self.g1["joint_limits"]))
        for name, value in targets.items():
            if not np.isfinite(value) or not limits[name][0] <= value <= limits[name][1]:
                raise RequestRejected(f"Joint target outside measured limits: {name}")

    def _targets(self, command):
        if self.closed or self.read_state().ended:
            raise RequestRejected("Episode has ended")
        if not command.arms or set(command.arms) - set(SIDES):
            raise RequestRejected("Expected left/right arm commands")
        poses, joints, grippers = {}, {}, dict(self.grippers)
        for side, target in command.arms.items():
            if isinstance(target, JointTarget):
                if len(target.joints) != 7:
                    raise RequestRejected("G1 arms have seven joints")
                joints.update(zip(ARM_NAMES[side], target.joints))
            else:
                poses[side] = target.pose.model_dump()
            if target.gripper is not None:
                grippers[side] = target.gripper
        if poses:
            solved = self.ik.solve(self.g1, poses)
            solved.update(joints)
            joints = solved
        for side, opening in grippers.items():
            joints.update(zip(HAND_NAMES[side], (1. - opening) * CLOSED[side]))
        self._check_targets(joints)
        return joints, grippers

    def validate_commands(self, commands, mode):
        # Solve/validate before executing any command. No simulator calls here.
        for command in commands:
            if command.kind == "native":
                self._trajectory(command)
            elif command.kind in ("pose", "joints"):
                self._targets(command)
            else:
                raise RequestRejected("Unsupported command kind")

    def _act(self, action):
        try:
            self.observation = self.transport.act(action)
        except Exception:
            self.observation_uncertain = True
            raise
        self.observation_uncertain = False
        self.version += 1
        return StepReceipt(accepted=True, state=self.read_state(),
                           diagnostics={"scoring": "withheld", "collision_checking": False})

    def step_pose(self, command):
        joints, grippers = self._targets(command)
        # Bounded target increments; measured joints remain the authoritative state.
        measured = dict(zip(self.g1["joint_names"], self.g1["joint_positions"]))
        delta = 2.0 * self.g1["control_dt"] * self.steps_per_command
        joints = {n: float(np.clip(v, measured[n] - delta, measured[n] + delta)) for n, v in joints.items()}
        limits = dict(zip(self.g1["joint_names"], self.g1["joint_limits"]))
        joints = {n: float(np.clip(v, *limits[n])) for n, v in joints.items()}
        previous = self.grippers
        self.grippers = grippers
        try:
            return self._act({"joint_targets": joints, "steps": self.steps_per_command})
        except Exception:
            self.grippers = previous
            raise

    step_joints = step_pose

    def _trajectory(self, command):
        values = np.asarray(command.values, dtype=float)
        if not 3 <= len(values) <= 96 or len(values) % 3 or not np.isfinite(values).all():
            raise RequestRejected("Navigation requires 1..32 base-frame x,y,yaw waypoints")
        return values.reshape(-1, 3).tolist()

    def step_native(self, command):
        if self.closed or self.read_state().ended:
            raise RequestRejected("Episode has ended")
        if len(command.values) == 1:
            bounds = self.g1.get("base_height_bounds")
            height = command.values[0]
            if (self.g1.get("base_height_command") is None or not bounds
                    or not np.isfinite(height) or not bounds[0] <= height <= bounds[1]):
                raise RequestRejected("Native base-height command unavailable or outside declared bounds")
            return self._act({"base_height": float(height), "steps": self.steps_per_command})
        return self._act({"trajectory": self._trajectory(command), "stop": False})

    def preview_joints(self, commands):
        raise RequestRejected("Joint collision preview is unavailable")

    def capture(self, cameras=None, *, high_resolution=False):
        self.read_state()  # Never relabel a pre-action snapshot as current after transport failure.
        names = list(self.observation["vision"]) if cameras is None else cameras
        if set(names) - self.observation["vision"].keys():
            raise RequestRejected("Unknown camera")
        frames = {}
        for name in names:
            view = self.observation["vision"][name]
            frames[name] = CameraFrame(rgb=np.asarray(view["color"], dtype=np.uint8),
                depth_m=np.asarray(view["depth"], dtype=np.float32).squeeze(),
                intrinsic_K=np.asarray(view["intrinsic_matrix"]),
                T_world_from_optical=np.asarray(self.g1["episode_from_base"]) @ np.asarray(view["camera_to_base"]))
        return CapturedObservation(self.episode_id, self.version, time.time(),
                                   self.read_state().model_dump(mode="json"), frames,
                                   terminated=self.read_state().ended)

    def finish(self, reason, status=None):
        if status is not None and status != "success":
            raise RequestRejected("G1 uses upstream's default success-only finish tool")
        if reason == "completion_claimed" and status == "success" and not self.read_state().ended:
            self._act({"trajectory": [], "stop": True})
        return {"task_success": None, "reason": reason, "status": status}

    def close(self):
        self.closed = True
