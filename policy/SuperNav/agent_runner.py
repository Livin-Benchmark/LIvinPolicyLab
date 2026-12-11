"""Run one SuperNav Codex agent episode against a Livin bridge (SuperNav environment).

Reuses SuperNav's CodexAgent: run-local CODEX_HOME, direct MCP tool mode, native
logs and canonical events. The benchmark process owns the simulator and the bridge.
"""

import argparse
from dataclasses import asdict
import json
import hashlib
import os
from pathlib import Path
import subprocess
import shutil
import sys

import yaml

from .geometry import validate_policy_config


def agent_settings(config):
    agent = dict(config["agent"])
    if agent.get("client", "codex") != "codex":
        raise ValueError("Only the SuperNav Codex client is integrated")
    agent_cfg = dict(
        command=agent.get("command", "codex"), provider_mode=agent.get("provider_mode", "user"),
        timeout_s=int(agent["timeout_s"]), sandbox=agent.get("sandbox", "read-only"),
        approval=agent.get("approval", "never"), mcp_tools_approval="approve",
        mcp_startup_timeout_s=int(agent.get("mcp_startup_timeout_s", 30)),
        mcp_tool_timeout_s=int(agent.get("mcp_tool_timeout_s", 600)), skip_git_repo_check=True,
        extra_args=["-c", f'model_reasoning_effort="{agent["reasoning_effort"]}"'],
    )
    for key in ("provider", "env_key"):
        if key in agent:
            agent_cfg[key] = agent[key]
    return agent_cfg, dict(name=agent["model"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--bridge-port", type=int, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--instruction-file", type=Path, required=True)
    args = parser.parse_args(argv)
    from supernav.runtime.codex_agent import CodexAgent

    config = yaml.safe_load(args.config.read_text())
    geometry = validate_policy_config(config)
    movement = 'visual_point'
    instruction = args.instruction_file.read_text(encoding='utf-8')
    agent_cfg, model_cfg = agent_settings(config)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    mcp_args = ['-m', 'LivinPolicyLab.policy.SuperNav.livin_mcp', '--bridge-port', str(args.bridge_port)]
    run_config = dict(
        mcp={},
        environment={},
        _mcp_launch=dict(name="navigation", command=sys.executable, args=mcp_args, transport="stdio",
                         environment=dict(PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=os.environ.get("PYTHONPATH", ""))),
        agent_policy="",
    )
    # Minimal mode disables shell, web search, plugins and project docs, so the agent
    # cannot read benchmark files; the complete task prompt is passed explicitly.
    arm_cfg = dict(movement=movement, skill_mode='native', prompt_mode='minimal')
    from .native_skills import prepare_snapshot, navigation_prompt, SKILLS
    source = Path(os.environ.get('SUPERNAV_SOURCE', config['source_path']))
    if not source.is_absolute():
        source = Path(__file__).resolve().parents[2] / source
    snapshot = prepare_snapshot(source, args.run_dir)
    shutil.copy2(source / 'configs/methods/geo-based-executor.json', args.run_dir / 'upstream_recipe.json')
    version = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    (args.run_dir / 'upstream_revision.txt').write_text(version + '\n')
    adapter_snapshot = args.run_dir / 'adapter_source'
    adapter_snapshot.mkdir()
    for path in Path(__file__).parent.iterdir():
        if path.suffix in ('.py', '.md', '.yml'):
            shutil.copy2(path, adapter_snapshot / path.name)
    manifest = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(adapter_snapshot.iterdir())}
    (args.run_dir / 'adapter_source_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    shutil.copy2(args.config, args.run_dir / 'effective_deploy.yml')
    arm_cfg.update(skill_mode='native', skill_names=list(SKILLS),
                   _skill_snapshot_root=str(snapshot.snapshot_root))
    mcp_args.extend(['--skill-snapshot', str(snapshot.snapshot_root),
                     '--skill-audit', str(args.run_dir / 'skill_reads.jsonl')])
    prompt = navigation_prompt(instruction, asdict(geometry))

    agent = CodexAgent()
    project = agent.prepare_project(run_dir=args.run_dir, workspace_root=args.run_dir, config=run_config,
                                    arm_cfg=arm_cfg, agent_cfg=agent_cfg, model_cfg=model_cfg)
    (project / '.native_skill_full_access').unlink()
    settings_path = project / '.codex_home/config.toml'
    settings = settings_path.read_text()
    if 'shell_tool = true' not in settings:
        raise RuntimeError('Upstream native skill shell configuration changed')
    settings_path.write_text(settings.replace('shell_tool = true', 'shell_tool = false'))
    agent.validate_environment(agent_cfg=agent_cfg)
    summary = dict(model=model_cfg["name"], reasoning_effort=config["agent"]["reasoning_effort"],
                   movement=movement, geometry=asdict(geometry),
                   instruction=instruction, prompt=prompt)
    from .native_skills import adapter_contract
    summary.update(adapter_contract=adapter_contract(config), skill_snapshot_sha256=snapshot.snapshot_sha256)
    try:
        from .continuation import run_stage_session
        result = run_stage_session(agent, prompt=prompt, run_dir=args.run_dir, project_dir=project,
                                   agent_cfg=agent_cfg, model_cfg=model_cfg, timeout_s=agent_cfg['timeout_s'])
        summary.update(returncode=result.returncode, duration_s=result.duration_s,
                       session_id=result.session_id, timed_out=False)
    except subprocess.TimeoutExpired:
        summary.update(returncode=124, timed_out=True)
    raw = args.run_dir / "raw.jsonl"
    if raw.is_file():
        events = agent.parse(raw, args.run_dir / "canonical.jsonl")
        calls = [event for event in events if event.get("type") == "tool_call"]
        summary.update(tool_calls=len(calls), final_message=next(
            (event.get("text") for event in reversed(events) if event.get("type") == "assistant_text"), None))
    (args.run_dir / "agent_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    return summary["returncode"]


if __name__ == "__main__":
    raise SystemExit(main())
