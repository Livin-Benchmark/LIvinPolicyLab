"""Compose upstream Direct tools with a mobile-base primitive."""
from uni_robot_agent.integrations.gripper import build_gripper_spec, create_session, DIRECT_TOOLS
from uni_robot_agent.integrations.composition import ToolModule
from LivinPolicyLab.policy.OpenRUA.navigation_tools import NavigationTools, navigation_policy


def get_integration_spec():
    navigation = ToolModule("navigation", lambda session: NavigationTools(session.episode),
                            {"navigate": navigation_policy(), "set_body_height": navigation_policy()})
    return build_gripper_spec(name="livin_g1", create_session=create_session,
                              tool_profiles={"direct": (*DIRECT_TOOLS, navigation)})
