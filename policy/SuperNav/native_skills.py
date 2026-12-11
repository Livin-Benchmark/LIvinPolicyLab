"""Verified upstream Skills, delivered through a restricted read-only MCP tool."""
import json
from pathlib import Path

SKILLS = ('global-navigation-geo-based-executor', 'localnav-pointnav-geo-based-executor')
NATIVE_GEOMETRY_CONTRACT = 'supernav-upstream-geometry-livin-v3'

def adapter_contract(config):
    return NATIVE_GEOMETRY_CONTRACT


def prepare_snapshot(source, run_dir):
    from supernav.runtime.skill_runtime import create_skill_snapshot
    snapshot = create_skill_snapshot(Path(source) / 'skills', run_root=Path(run_dir),
                                     skill_set_id='habitat-gs-native-v1')
    return snapshot


class SkillReader:
    def __init__(self, snapshot_root, audit_path=None):
        from supernav.runtime.skill_runtime import load_skill_snapshot
        snapshot = load_skill_snapshot(Path(snapshot_root))
        self.root = snapshot.skills_root.resolve()
        self.allowed = {p.relative_to(self.root).as_posix(): p.read_text(encoding='utf-8')
                        for name in SKILLS for p in (self.root / name).rglob('*')
                        if p.is_file() and not p.is_symlink()}
        for name in SKILLS:
            if name + '/SKILL.md' not in self.allowed:
                raise ValueError('Required upstream skill is missing: ' + name)
        self.reads = set()
        self.audit_path = Path(audit_path) if audit_path else None

    def read(self, path):
        # Exact manifest keys only: no filesystem access controlled by the model.
        if path not in self.allowed:
            raise ValueError('Unknown skill asset. Available paths: ' + ', '.join(sorted(self.allowed)))
        self.reads.add(path)
        if self.audit_path:
            with self.audit_path.open('a', encoding='utf-8') as stream:
                stream.write(json.dumps({'path': path}) + '\n')
        return self.allowed[path]

    def require(self, index):
        path = SKILLS[index] + '/SKILL.md'
        if path not in self.reads:
            raise ValueError('Read the complete upstream skill first with read_navigation_skill: ' + path)


def navigation_prompt(instruction, geometry):
    backend_detail = ("Visual-point parameters, candidate sampling, scoring and feedback are executed by the original SuperNav implementation. max_steps counts local path executions in this physical backend, not control ticks. One tool call may execute multiple path segments until the native goal_radius is reached or execution returns early.")
    return f'''Follow the official SuperNav geo-based-executor workflow and its complete Skills.
Before any scene tool, read_navigation_skill("{SKILLS[0]}/SKILL.md").
Before any visual-point navigation, read_navigation_skill("{SKILLS[1]}/SKILL.md").
Read referenced assets using the same tool with paths relative to the skill bundle
(for example {SKILLS[0]}/references/recovery-and-stop.md).
Skill files are supplied verbatim. Shell and arbitrary file access are disabled;
read_navigation_skill is the replacement for reading the installed skill files.
Only the instruction and current four-view observations are task evidence.

Physical-environment adaptations: the scene is already initialized; hab_init_scene
is called once per stage. Livin executes G1 physics, not Habitat discrete actions.
Its privileged local collision A* is bounded to {geometry['map_radius_m']:g} m
with {geometry['max_hop_m']:g} m hops, replacing the
native NavMesh follower. {backend_detail}
Camera mounting and calibration are supplied by Livin; the Habitat-specific
1.25 m camera-height statement in the original skill is not this robot's calibration.
The executor returns early on no progress or a per-action horizon; this is not STOP
and does not reset the episode budget. Use the official recovery playbook.
Distances and statuses are execution feedback, never target-success judgments.
The geo recipe disables the independent spatial-memory/close-audit tool. Maintain
the frontier and room memory in the conversation as directed by the Skills.
Call hab_close_session with outcome achieved or blocked and a reason. closed=true
closes the current stage. If terminal=false, initialize the next stage and follow
its returned instruction; otherwise finish. Benchmark success remains withheld.

YOUR ONLY TASK INSTRUCTION:
{instruction.strip()}
'''
