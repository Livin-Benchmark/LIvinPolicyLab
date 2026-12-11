# LivinPolicyLab Navigation Agent Guide

Adapted for LivinPolicyLab navigation integration.

LivinPolicyLab wraps each policy under `policy/<POLICY>/`. The shared service imports
`LivinPolicyLab.policy.<POLICY>.model`. This fork applies the original adapter workflow
to navigation inference; model-specific preprocessing and state stay in the adapter.

- Submission standard: [CONTRIBUTING.md](CONTRIBUTING.md).
- Public input/output and benchmark contract: [README.md](README.md).
- Use `.agents/skills/livinpolicylab-model-integration` to integrate a model and
  `.agents/skills/livinpolicylab-adapter-check` to audit one. The existing `.claude/skills`
  and `.cursor/skills` links point to these same skills.
- Keep root README.md and README_zh.md synchronized: structure, links, commands
  and tables match; translate prose. English is authoritative on conflict.

## Images are RGB from end to end

`decode_image_bit` and `decode_obs_images` return RGB, and the policy server hands `update_obs` /
`update_obs_batch` (when implemented) RGB. Treat this as settled, and note that it holds for a reason no caller can
reproduce: stored image bits come in **two byte formats**, and `decode_image_bit` reads a marker
inside each buffer to tell them apart and swap only where a swap is owed.

- **legacy** — a JPEG written by handing an RGB array straight to `cv2.imencode`, which reads it as
  BGR. The bytes are channel-reversed against the JPEG standard, and `cv2.imdecode` reverses them
  back. Everything collected before the marker existed is this.
- **standard** — a conforming RGB JPEG written by `encode_image_bit`, stamped with a JPEG `COM`
  segment holding `XPL-RGB1`. `cv2.imdecode` returns BGR for it, so it needs exactly one swap.

A `COLOR_BGR2RGB` added to "fix" a decode is therefore still always a bug, and now for a sharper
reason than before: the decoded pixels are indistinguishable to the eye — only the marker in the
encoded buffer tells the formats apart — so a caller-side swap is right on at most one of them and
silently wrong on the other. Channel
conversion is allowed **only inside `utils/process_data.py`**, which owns the distinction.

No channel conversion belongs in conversion, training, or eval code. Two exceptions only:

- Medium adapters: `COLOR_RGB2BGR` immediately before `cv2.VideoWriter.write(...)`, and
  `COLOR_BGR2RGB` immediately after `cv2.VideoCapture.read()`.
- A deliberate RGB→BGR conversion for a checkpoint trained on BGR data, opt-in through a documented
  `deploy.yml` key that defaults to RGB (document `input_color_order` in the policy README).

## Decoding goes through the shared helpers

`model.py` never decodes. The server decodes every observation it forwards, including for custom
RPCs, so `obs["vision"][<camera>]["color"]` is already an array; adapters only reshape, cast, resize.

Offline code — conversion scripts and training dataloaders — decodes **only** with
`decode_image_bit` from `LivinPolicyLab.utils.process_data`, and encodes **only** with its inverse
`encode_image_bit`. That is the single supported pair: image bits come in the two byte formats above
and carry further inconsistency in their container layouts from earlier data versions, and only
these functions handle every case. Never hand-roll `cv2.imdecode` / `np.frombuffer` / PIL decoding —
a hand-rolled decoder is right on one byte format and reverses the channels on the other, whichever
way it is written, and the rest trip over the older layouts.

Mechanically, `cv2.imdecode` must not appear outside `utils/process_data.py`, and image bits that
get **stored or published** — trajectory files, converted datasets — must come from
`encode_image_bit`, never from a bare `cv2.imencode`, which omits the marker and so writes a buffer
that can only be read as legacy — channel-reversed on decode if the frame was converted to BGR
before encoding, and even when fed RGB it mints more legacy data that every conforming viewer shows
reversed. The why is in README,
[image encoding](README.md#image-encoding).


## Navigation and deployment

- Keep model.py, deploy.py and the install/start/eval/client entrypoints required
  by CONTRIBUTING.md. The benchmark supplies existing environment/client objects
  to deploy.eval_one_episode; shared navigation-loop reuse is allowed.
- Inputs use configured observation fields; outputs are cumulative base_link
  trajectory/stop. Preserve native history, caches, control selection and STOP,
  and document execution adaptations in the policy README.
- One active episode per model process; the benchmark must reset between episodes.
  Request IDs and trial IDs are metadata, not isolated model states.
- Import paths must resolve LivinPolicyLab from its parent. Navigation model paths
  come from deploy.yml; shared code does not depend on parent robot configuration.
- Keep policy_name equal to its directory, with protocol: ws, host and port.
  Navigation replaces mechanical-arm dimension/registry fields with the documented
  trajectory contract. This fork does not implement training or multi-episode batch.

## Changes and checks

Run static checks and relevant tests from this checkout. Use native model
interpreters for runtime changes. Report commands/results and unrun checks; CPU
fixtures or service readiness do not establish real navigation behavior.
Preserve LICENSE and upstream attribution/history. Do not publish without a user
request. Keep weights, environments, model-source checkouts and run logs out of Git.

Public documentation lives in the root and policy READMEs and CONTRIBUTING.md.
Local `docs/` and `.scratch/` are ignored working records, not required deliverables;
public code and rules must not depend on them. Do not recreate mandatory task-log,
architecture-page or per-run validation-document maintenance requirements.
