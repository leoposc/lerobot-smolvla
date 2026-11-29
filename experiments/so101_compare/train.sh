#!/usr/bin/env bash
# Train the stock SmolVLA or CustomSmolVLA on svla_so101_pickplace with identical settings.
# The VLM is frozen in both (train_expert_only=True); only the action expert + projections train.
# Episodes 45-49 are held out for eval_offline.py.
#
#   experiments/so101_compare/train.sh custom_smolvla [steps]
#   experiments/so101_compare/train.sh smolvla [steps]
#
# Extra args after [steps] are forwarded to lerobot-train (e.g. --resume=true).
set -euo pipefail

POLICY=${1:?"usage: train.sh custom_smolvla|smolvla [steps] [extra lerobot-train args]"}
STEPS=${2:-5000}
shift $(($# >= 2 ? 2 : 1))

case "$POLICY" in
custom_smolvla) POLICY_ARGS=(--policy.discover_packages_path=CustomSmolVLA) ;;
# Stock default load_vlm_weights=False builds a *randomly initialised* VLM; the custom one
# always loads the pretrained SmolVLM2 weights, so we must turn this on for a fair comparison.
smolvla) POLICY_ARGS=(--policy.load_vlm_weights=true) ;;
*)
  echo "unknown policy: $POLICY" >&2
  exit 1
  ;;
esac

cd "$(dirname "$0")/../.." # repo root

lerobot-train \
  --policy.type="$POLICY" "${POLICY_ARGS[@]}" \
  --policy.train_expert_only=true \
  --policy.freeze_vision_encoder=true \
  --policy.push_to_hub=false \
  --dataset.repo_id=lerobot/svla_so101_pickplace \
  --dataset.episodes="[$(seq -s, 0 44)]" \
  --batch_size=12 \
  --steps="$STEPS" \
  --save_freq=500 \
  --log_freq=50 \
  --num_workers=4 \
  --seed=1000 \
  --wandb.enable=false \
  --job_name="so101_${POLICY}" \
  --output_dir="outputs/train/so101_${POLICY}" \
  "$@"
