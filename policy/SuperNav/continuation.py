"""Continue native single-task Codex sessions across benchmark stage boundaries."""
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import time


def resume_arguments(arguments, session_id):
    """exec resume lacks exec's -C/--sandbox flags; preserve their semantics."""
    if 'exec' not in arguments:
        return arguments  # Native harness version/help/MCP capability probes.
    index = arguments.index('exec')
    before, tail = arguments[:index], arguments[index+1:]
    options, prompt = tail[:-1], tail[-1]
    adapted = []
    cursor = 0
    while cursor < len(options):
        option = options[cursor]
        if option in ('-C', '--cd'):
            cursor += 2  # The native runner already supplies cwd=project_dir.
        elif option in ('--sandbox', '-s'):
            adapted.extend(['-c', 'sandbox_mode=' + json.dumps(options[cursor+1])])
            cursor += 2
        else:
            adapted.append(option)
            cursor += 1
    return [*before, 'exec', 'resume', *adapted, session_id, prompt]


def run_stage_session(agent, *, prompt, run_dir, project_dir, agent_cfg, model_cfg, timeout_s):
    """Resume only after a real intermediate STOP, with the same native session ID."""
    started = time.monotonic()
    generation = 0
    current_cfg = dict(agent_cfg)
    state_path = run_dir.parent / 'stage_continuation.json'
    turn = 0
    while True:
        folder = run_dir / 'turns' / f'{turn:03d}'
        folder.mkdir(parents=True)
        remaining = max(1, int(timeout_s - (time.monotonic()-started)))
        try:
            result = agent.run(prompt=prompt, run_dir=folder, project_dir=project_dir,
                               agent_cfg=current_cfg, model_cfg=model_cfg, timeout_s=remaining)
        finally:
            for name in ('raw.jsonl', 'stderr.log'):
                source = folder / name
                if source.exists():
                    with source.open('rb') as stream, (run_dir / name).open('ab') as destination:
                        shutil.copyfileobj(stream, destination)
            session = folder / 'codex_session.jsonl'
            if session.exists():
                shutil.copy2(session, run_dir / session.name)
        state = json.loads(state_path.read_text()) if state_path.exists() else {}
        if (result.returncode != 0 or state.get('terminal', True)
                or state.get('generation', 0) <= generation):
            break
        if not result.session_id:
            raise RuntimeError('Cannot preserve conversation across stages: native session ID is missing')
        generation = state['generation']
        wrapper = run_dir / f'resume_stage_{generation}.py'
        wrapper.write_text(
            '#!' + os.sys.executable + '\n'
            'import os,sys\n'
            'from LivinPolicyLab.policy.SuperNav.continuation import resume_arguments\n'
            f'command={str(agent_cfg["command"])!r}\n'
            f'args=resume_arguments(sys.argv[1:], {result.session_id!r})\n'
            'os.execvp(command,[command,*args])\n')
        wrapper.chmod(0o700)
        current_cfg = dict(agent_cfg, command=str(wrapper))
        prompt = (
            'The benchmark has another navigation stage in this SAME physical episode. '
            'Your previous close finished only the preceding stage; terminal=false. '
            'Continue this same conversation, retaining explored-room/frontier memory. '
            'The robot and total budgets have NOT been reset. The MCP connection is new: '
            'read the global and local navigation Skills again with read_navigation_skill, '
            'then call hab_init_scene once to receive the current views. '
            'Navigate the next instruction and close its stage using the official workflow.\n'
            'NEXT STAGE INSTRUCTION:\n' + state['instruction'])
        (run_dir / f'continuation_{generation}.json').write_text(json.dumps(
            dict(session_id=result.session_id, generation=generation, prompt=prompt), indent=2))
        turn += 1
    return replace(result, duration_s=time.monotonic()-started, raw_path=run_dir/'raw.jsonl',
                   stderr_path=run_dir/'stderr.log', export_path=run_dir/'raw.jsonl')
