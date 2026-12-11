"""A base trajectory tool sharing RUA's episode resource and receipt protocol."""
from uni_robot_agent.tools.toolkit import ToolProvider, ToolSpec, ToolOutput, ActionOutcome, bind_tools, schema
from uni_robot_agent.services.environment.contracts import NativeCommand, StepRequest
from uni_robot_agent.execution.scheduler import ToolExecutionPolicy


def navigation_policy():
    return ToolExecutionPolicy(resource_key="episode", return_mode="background", concurrency="exclusive", mutates_world=True)


class NavigationTools(ToolProvider):
    provider_id = "navigation"

    def __init__(self, episode):
        self.episode = episode

    def get_tools(self):
        spec = ToolSpec("navigate", "Walk a cumulative trajectory in the current base frame: x forward, y left, yaw radians. "
                        "Interactive navigation yields after at most 100 control steps (2 simulated seconds) or a 10-second wall-time boundary. Unfinished waypoints are not executed automatically. Inspect navigation.status and the fresh observation, then choose a new current-base-frame route or recovery; do not blindly replay the original route. Arms retain joint targets while walking. "
                        "Observe again afterward; movement can fail or collide.",
                        schema({"trajectory": {"type": "array", "minItems": 1, "maxItems": 32,
                            "items": {"type": "array", "minItems": 3, "maxItems": 3,
                                      "items": {"type": "number"}}}}, ["trajectory"]))
        height = ToolSpec("set_body_height", "Set the native GR00T pelvis-height command in metres (0.55..0.74). "
                          "The WBC bends the legs through physical control; this does not set a robot pose. "
                          "Advances one command interval with zero navigation velocity and retains arm joint targets. "
                          "Repeat and observe measured height; tracking or balance may fail.",
                          schema({"metres": {"type": "number", "minimum": .55, "maximum": .74}}, ["metres"]))
        return bind_tools([spec, height], provider_id=self.provider_id,
                          handlers={"navigate": self.navigate, "set_body_height": self.set_body_height},
                          invoke=self.episode.invoke)

    def set_body_height(self, metres):
        self.episode.require_active()
        reply = self.episode.publish(self.episode.env.step(StepRequest(
            command=NativeCommand(values=[float(metres)]),
            expected_state_version=self.episode.state.state_version)))
        return ToolOutput(extra={"state": reply.state_after.model_dump(mode="json"), "feedback": reply.feedback},
                          action=ActionOutcome(complete=not reply.state_after.ended, executed="some", stopped=None))

    def navigate(self, trajectory):
        self.episode.require_active()
        reply = self.episode.publish(self.episode.env.step(StepRequest(
            command=NativeCommand(values=[float(v) for point in trajectory for v in point]),
            expected_state_version=self.episode.state.state_version)))
        navigation = reply.state_after.metadata.get("navigation")
        complete = navigation.get("status") == "reached" if navigation else not reply.state_after.ended
        return ToolOutput(extra={"state": reply.state_after.model_dump(mode="json"), "feedback": reply.feedback,
                                 "navigation": navigation},
                          action=ActionOutcome(complete=complete,
                              executed="none" if navigation and navigation.get("executed_control_steps") == 0 else "some",
                              stopped=None))
