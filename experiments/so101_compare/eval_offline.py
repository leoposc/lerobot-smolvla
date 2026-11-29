"""Offline comparison of trained SmolVLA / CustomSmolVLA checkpoints on held-out episodes.

For every checkpoint, on the same frames and with the same random noise/time draws:
  * val_loss  : flow-matching training loss (what lerobot-train logs as `loss`)
  * chunk_mae : mean |predicted action chunk - recorded chunk| in dataset units (degrees for SO-101),
                using the full sample_actions inference path (10 Euler steps)
  * first_mae : same, but only for the first action of each chunk

    python experiments/so101_compare/eval_offline.py \
        outputs/train/so101_smolvla/checkpoints/last/pretrained_model \
        outputs/train/so101_custom_smolvla/checkpoints/last/pretrained_model
"""

import argparse
import json
from pathlib import Path

import torch

import CustomSmolVLA  # noqa: F401  registers "custom_smolvla"
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import get_policy_class, make_pre_post_processors


@torch.no_grad()
def evaluate(ckpt: str, dataset: LeRobotDataset, args) -> dict:
    cfg = PreTrainedConfig.from_pretrained(ckpt)
    cfg.device = args.device
    policy = get_policy_class(cfg.type).from_pretrained(ckpt, config=cfg).to(args.device).eval()
    preprocessor, postprocessor = make_pre_post_processors(
        cfg, pretrained_path=ckpt, preprocessor_overrides={"device_processor": {"device": args.device}}
    )

    indices = list(range(0, len(dataset), args.stride))
    loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(dataset, indices), batch_size=args.batch_size, num_workers=4, shuffle=False
    )

    torch.manual_seed(args.seed)  # identical noise / time samples for every checkpoint
    loss_sum = mae_sum = first_sum = n_valid = n_first = n_samples = 0.0
    for batch in loader:
        gt = batch["action"].to(args.device)  # (B, chunk, action_dim), unnormalized
        valid = ~batch["action_is_pad"].to(args.device)  # (B, chunk)
        batch = preprocessor(batch)  # normalizes state + action, tokenizes task

        loss, _ = policy.forward(batch)
        loss_sum += loss.item() * gt.shape[0]
        n_samples += gt.shape[0]

        pred = postprocessor(policy.predict_action_chunk(batch)).to(args.device)  # unnormalized
        err = (pred - gt).abs().mean(-1)  # (B, chunk)
        mae_sum += (err * valid).sum().item()
        n_valid += valid.sum().item()
        first_sum += err[:, 0].sum().item()
        n_first += gt.shape[0]

    return {
        "type": cfg.type,
        "val_loss": loss_sum / n_samples,
        "chunk_mae": mae_sum / n_valid,
        "first_mae": first_sum / n_first,
        "n_samples": int(n_samples),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoints", nargs="+", help=".../checkpoints/<step>/pretrained_model dirs")
    p.add_argument("--repo-id", default="lerobot/svla_so101_pickplace")
    p.add_argument("--episodes", default="45,46,47,48,49", help="held-out episodes")
    p.add_argument("--stride", type=int, default=10, help="evaluate every n-th frame")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", default="outputs/eval/so101_compare.json")
    args = p.parse_args()

    # Both policies share chunk_size, so one dataset with action chunks serves all checkpoints.
    chunk_size = PreTrainedConfig.from_pretrained(args.checkpoints[0]).chunk_size
    fps = LeRobotDataset(args.repo_id, episodes=[0]).fps
    dataset = LeRobotDataset(
        args.repo_id,
        episodes=[int(e) for e in args.episodes.split(",")],
        delta_timestamps={"action": [i / fps for i in range(chunk_size)]},
    )
    print(f"held-out episodes {args.episodes}: {dataset.num_frames} frames, every {args.stride}th evaluated")

    results = {}
    for ckpt in args.checkpoints:
        results[ckpt] = evaluate(ckpt, dataset, args)
        print(json.dumps({ckpt: results[ckpt]}, indent=2))
        torch.cuda.empty_cache()

    print(f"\n{'checkpoint':70s} {'type':15s} {'val_loss':>9s} {'chunk_mae':>10s} {'first_mae':>10s}")
    for ckpt, r in results.items():
        print(f"{ckpt[-70:]:70s} {r['type']:15s} {r['val_loss']:9.4f} {r['chunk_mae']:10.3f} {r['first_mae']:10.3f}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"\nsaved to {args.out}")


if __name__ == "__main__":
    main()
