"""Host the G1 backend, then run the unmodified upstream RUA CLI."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bridge-url", required=True)
    parser.add_argument("--groot-source", required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--model", default="gpt-6-astra")
    parser.add_argument("--max-turns", type=int, default=100)
    parser.add_argument("--timeout-s", type=int, default=3600)
    parser.add_argument("--steps-per-command", type=int, default=5)
    args = parser.parse_args()
    import uni_robot_agent.integrations as integrations
    from uni_robot_agent.cli import main as rua_main
    from uni_robot_agent.services.environment.contracts import EpisodeInfo
    from uni_robot_agent.services.environment.service import EnvironmentService
    from uni_robot_agent.services.environment.routes import build_router
    from uni_robot_agent.services.hosting import HttpServer, create_app
    from uni_robot_agent.artifacts.store import ArtifactStore
    from .backend import G1Backend
    from .bridge import Transport
    from .ik import G1IK

    # Add an external integration namespace without editing the upstream checkout.
    integrations.__path__.append(str(Path(__file__).parent / "integrations"))
    backend = G1Backend(Transport(args.bridge_url), G1IK(args.groot_source), args.run_dir.name,
                        steps_per_command=args.steps_per_command)
    info = EpisodeInfo(episode_id=args.run_dir.name, integration="livin_g1", task=backend.observation["instruction"],
                       environment=backend.description, metadata={"instruction": backend.observation["instruction"]})
    service = EnvironmentService(backend, info, ArtifactStore(args.run_dir / "environment"))
    host = HttpServer(create_app(build_router(service), on_close=service.close))
    try:
        service.initialize()
        host.start_background()
        rua_main(["run", "--integration", "livin_g1", "--env-url", host.url,
                  "--model", args.model, "--tool-profile", "direct", "--no-sam3",
                  "--max-turns", str(args.max_turns), "--episode-timeout-s", str(args.timeout_s),
                  "--output-dir", str(args.run_dir / "agent")], _supervised=True)
    finally:
        host.stop()
        service.close()


if __name__ == "__main__":
    main()
