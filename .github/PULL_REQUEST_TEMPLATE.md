<!-- Policy submission — see CONTRIBUTING.md. Remove inapplicable sections. -->

## Policy

- Name / paper / upstream repo:
- Model variant and checkpoint source:
- Required observations and navigation execution behavior:
- Scope: inference only

## Components

- [ ] install.sh or documented upstream-native installation steps
- [ ] model.py and __init__.py
- [ ] Shared RGB codec; native preprocessing; no unjustified channel swaps
- [ ] deploy.yml with matching policy_name, protocol, host and port
- [ ] deploy.py with eval_one_episode(TASK_ENV, model_client)
- [ ] eval.sh, setup_eval_policy_server.sh and setup_eval_env_client.sh
- [ ] Policy README with install, checkpoint, input/output and eval instructions

## Testing

- [ ] bash -n and Python compilation
- [ ] Applicable interface/loop tests, including encoded images and reset
- [ ] Model smoke: command and result, or reason not run
- [ ] Benchmark evaluation: command and result, or reason not run

## Checkpoint

Download instructions (required for leaderboard evaluation).

## Limitations / notes

Native execution adaptations and unresolved integration issues.
