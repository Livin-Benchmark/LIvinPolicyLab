---
name: livinpolicylab-model-integration
description: Integrate a navigation policy into LivinPolicyLab as a policy/<POLICY>/ adapter, including model.py, deploy.py, deploy.yml, installation and evaluation scripts. Use when adding or updating a policy or debugging its inference/deployment loop.
---

Adapted for LivinPolicyLab navigation integration.

# LivinPolicyLab Model Integration

Read repository-root AGENTS.md and CONTRIBUTING.md. Follow the original per-policy
adapter workflow with the navigation interfaces documented in README.md.
Use upstream inference code and an existing navigation adapter as references.

## Workflow

1. Establish upstream source/checkpoint paths, model environment and required
   navigation observations from available context or explicit assumptions.
2. Read the native inference and execution code. Preserve preprocessing, history,
   caches, action selection and STOP; document necessary adaptations in the policy
   README. Prefer an available native continuous-control route.
3. Create the required files from CONTRIBUTING.md. Implement model.py and
   deploy.yml, installation instructions and service/eval wrappers.
4. Provide deploy.py with eval_one_episode(TASK_ENV, model_client). Reuse the
   shared navigation loop where appropriate. The benchmark supplies the environment
   and WS client; deploy neither loads weights nor constructs the simulator.
5. Run static checks and interface tests, including encoded images, history/reset,
   whole-segment execution, STOP and propagated failures. Run native model smoke
   and benchmark evaluation where available; report missing dependencies or
   environment incompatibilities without claiming success.
6. Document install/launch/eval commands, inputs/outputs, checkpoint sources and
   limitations in the policy README. Keep public root READMEs synchronized.

## Conventions

- Service imports LivinPolicyLab.policy.<POLICY>.model; keep __init__.py present.
- Shared transport decodes RGB. Adapters do native preprocessing, not another decode.
- Use encode_image_bit for transmitted images and shared navigation helpers for
  trajectory/STOP. Apply original RGB handling rules from AGENTS.md.
- Current adapters are single-episode and inference-only; no training-release
  timeline, manipulation action dimensions or unsupported batch methods are needed.
- Follow CONTRIBUTING.md's existing installation exceptions and reporting rules.
  Fresh-install audits and asset manifests are not additional universal gates.

## Agentic (tool-calling) policies

The WS protocol is request/response initiated by the benchmark; the service cannot
call the simulator. An agent that requests observations or motion itself (LLM tool
calls, as in SuperNav) uses one of two structures:

- **Agent in deploy.py.** `eval_one_episode` runs the agent loop in the simulator
  client. Tools wrap `TASK_ENV.get_obs()` (no physics advance) and
  `TASK_ENV.take_action({trajectory, stop})`. `model.py` is a stub whose
  `get_action` raises. Keep the harness
  light (HTTP clients, numpy, PIL). Serve local models separately, for example as
  an OpenAI-compatible endpoint, instead of installing them into the simulator env.
- **Agent in the service.** The agent runs in a thread inside `model.py`; each tool
  call blocks on a queue. deploy.py loops: send `begin`/`tool_result` RPCs, receive
  the next tool request, execute it on `TASK_ENV`, and return the result. This keeps
  dependencies and benchmark objects out of the agent's reach.

Either way, use only `get_obs`, `take_action` and `is_episode_end`. Never read
task targets, GT routes or other `TASK_ENV` internals. Every motion goes through
`take_action` and counts toward the control budget. Declare and enforce limits on
tool and LLM calls, because observations do not consume simulation time. Declare
the cameras used: `navigation.yml` provides multiple views, while most baselines use
`front`. Archive the tool trace (name, arguments, decision index) and disclose the
model version, prompts, tool set and budgets in the policy README. LLM API runs are
not deterministic. Report them as a separate agent category, not alongside
single-model policies.

`policy/SuperNav/` implements the first structure: `bridge.py` (tools over
`TASK_ENV`, executed on the simulator thread), `agent_runner.py` (agent client in its
own environment), a stub `model.py`, and `tests/test_supernav_bridge.py`. Start new
agentic adapters from it. Primitive motions must exceed the executor's segment
completion tolerances, or they complete without moving.

Finish with changed files, commands/results, supported inputs/execution behavior
and anything unverified. Local research, tickets and machine-specific validation
records are not versioned deliverables or required maintenance tasks.
