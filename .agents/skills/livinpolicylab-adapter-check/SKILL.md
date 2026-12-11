---
name: livinpolicylab-adapter-check
description: Audit a policy/<POLICY>/ navigation adapter against LivinPolicyLab's submission workflow: required files, model/deploy contracts, image handling, scripts, tests, README and checkpoints. Use when asked to check or review an adapter.
---

Adapted for LivinPolicyLab navigation integration.

# LivinPolicyLab Adapter Check

Read CONTRIBUTING.md, AGENTS.md and the policy README. Audit read-only unless
fixes were requested. Apply the original adapter checks to navigation interfaces.

## Checks

1. Files: required README, __init__.py, model.py, deploy.py, deploy.yml, eval.sh,
   setup_eval_policy_server.sh and setup_eval_env_client.sh. Installation must
   have install.sh or the documented upstream-recipe exception. This fork is
   inference-only, so training/data-conversion files are not required.
2. Configuration: policy_name matches the directory; protocol, host, port,
   observation mapping and model paths are explicit and match script usage.
3. Model: update_obs/get_action/reset preserve native preprocessing, history,
   queues, caches, selected execution and STOP. Check continuous-control selection
   and stated adaptations; loading alone does not establish algorithm correctness.
4. Images: model receives decoded RGB. LivinPolicyLab encoded inputs/outputs use
   shared codec helpers. Flag extra decoding or unjustified channel swaps.
5. Deploy/scripts: eval_one_episode accepts the existing environment and client,
   resets model state, obtains observations, preserves whole segments, delivers
   STOP and propagates errors. Check launch/readiness/cleanup and exact eval args.
   Smoke is not a substitute for deploy or actual navigation execution.
6. Static/runtime: run applicable syntax and interface checks, including encoded
   image RPC, history/reset and deployment loop tests. Use the native environment
   for model smoke; report benchmark results only when actually executed.
7. README: source/checkpoint attribution, install/eval commands, observation and
   action semantics, environment requirements and known limitations are clear.
8. PR readiness: use the original-style PR template, with validation results and
   checkpoint availability. No local deployment diary, ticket, architecture page
   or per-run audit document is required as a repository artifact.

Report pass/fail/not run per check with file references and concrete fixes. Never
mark a command as passed from inspection alone. Distinguish source/runtime/actual
navigation evidence in the report without introducing extra mandatory gates.
