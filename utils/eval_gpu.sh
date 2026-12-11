# Sourced by eval.sh before parsing its --smoke or -- client command.
policy_gpu_env=()
if [[ ${1:-} == --policy-gpu ]]; then
  if [[ ! ${2:-} =~ ^[0-9]+$ ]]; then
    echo '--policy-gpu requires a nonnegative GPU index' >&2
    exit 2
  fi
  policy_gpu_env=(CUDA_VISIBLE_DEVICES="$2" LIVINPOLICYLAB_POLICY_GPU="$2")
  shift 2
fi
