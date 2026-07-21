from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from csl.data import (
    DATASETS,
    build_class_index,
    class_prior,
    fetch_images,
    get_labels,
    load_dataset,
    sample_comparative_triplets,
)
from csl.loss import entropy_loss, pair_similarity, prior_loss, ranking_loss, soft_comparative_loss
from csl.model import SimpleCNN
from csl.utils import choose_device, clustering_metrics, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Minimal CSL-Full training example.")
    parser.add_argument("--dataset", choices=DATASETS, default="mnist")
    parser.add_argument("--data-root", type=Path, default=Path("./data"))
    parser.add_argument("--output-dir", type=Path, default=Path("./outputs"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-download", action="store_true")

    parser.add_argument("--rho-high", type=float, default=0.8)
    parser.add_argument("--rho-low", type=float, default=0.2)
    parser.add_argument("--rank-beta", type=float, default=1.0)
    parser.add_argument("--rank-tau", type=float, default=0.1)
    parser.add_argument("--lambda-prior", type=float, default=1.0)
    parser.add_argument("--lambda-ent", type=float, default=0.05)

    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--steps-per-epoch", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--prior-batch-size", type=int, default=1024)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument("--max-test", type=int, default=None)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not (0.0 <= args.rho_low < args.rho_high <= 1.0):
        raise ValueError("--rho-low and --rho-high must satisfy 0 <= rho_low < rho_high <= 1.")
    if args.rank_tau <= 0.0:
        raise ValueError("--rank-tau must be positive.")
    if args.rank_beta < 0.0 or args.lambda_prior < 0.0 or args.lambda_ent < 0.0:
        raise ValueError("Loss weights must be non-negative.")
    if min(args.epochs, args.steps_per_epoch, args.batch_size, args.prior_batch_size) <= 0:
        raise ValueError("Epoch, step, and batch-size arguments must be positive.")


@torch.no_grad()
def evaluate(model: torch.nn.Module, dataset, device: torch.device, batch_size: int) -> dict[str, float]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    model.eval()
    preds = []
    labels = []
    for images, y in loader:
        probs = torch.softmax(model(images.to(device)), dim=1)
        preds.append(torch.argmax(probs, dim=1).cpu())
        labels.append(y.long().cpu())
    y_pred = torch.cat(preds).numpy()
    y_true = torch.cat(labels).numpy()
    return clustering_metrics(y_true, y_pred, num_classes=10)


def write_metrics(path: Path, row: dict[str, float | int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def main() -> None:
    args = parse_args()
    validate_args(args)
    set_seed(args.seed)
    device = choose_device(args.device)

    train_set = load_dataset(args.dataset, args.data_root, train=True, download=not args.no_download, max_items=args.max_train)
    test_set = load_dataset(args.dataset, args.data_root, train=False, download=not args.no_download, max_items=args.max_test)
    train_labels = get_labels(train_set, args.dataset)
    class_index = build_class_index(train_labels, num_classes=10)
    prior = class_prior(train_labels, num_classes=10).to(device)

    model = SimpleCNN(num_classes=10).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    metrics_path = args.output_dir / "metrics.csv"
    if metrics_path.exists():
        metrics_path.unlink()

    print(f"dataset={args.dataset} device={device} train={len(train_set)} test={len(test_set)}")
    print(f"rho_high={args.rho_high} rho_low={args.rho_low} rank_beta={args.rank_beta} rank_tau={args.rank_tau}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        totals = {"total_loss": 0.0, "soft_loss": 0.0, "rank_loss": 0.0, "prior_loss": 0.0, "entropy_loss": 0.0}
        for _ in range(args.steps_per_epoch):
            anchor_idx, high_idx, low_idx = sample_comparative_triplets(
                train_labels,
                class_index,
                args.batch_size,
                args.rho_high,
                args.rho_low,
            )
            x_anchor = fetch_images(train_set, anchor_idx, device)
            x_high = fetch_images(train_set, high_idx, device)
            x_low = fetch_images(train_set, low_idx, device)

            p_anchor = torch.softmax(model(x_anchor), dim=1)
            p_high = torch.softmax(model(x_high), dim=1)
            p_low = torch.softmax(model(x_low), dim=1)
            q_high = pair_similarity(p_anchor, p_high)
            q_low = pair_similarity(p_anchor, p_low)

            soft = soft_comparative_loss(q_high, q_low, args.rho_high, args.rho_low)
            rank = ranking_loss(q_high, q_low, args.rank_tau)

            prior_idx = torch.randint(0, len(train_set), (args.prior_batch_size,)).numpy()
            p_prior = torch.softmax(model(fetch_images(train_set, prior_idx, device)), dim=1)
            prior_reg = prior_loss(p_prior.mean(dim=0), prior)
            ent_reg = entropy_loss(p_prior)

            loss = soft + args.rank_beta * rank + args.lambda_prior * prior_reg + args.lambda_ent * ent_reg
            if not torch.isfinite(loss):
                raise FloatingPointError("CSL loss became non-finite.")

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            totals["total_loss"] += float(loss.detach().cpu())
            totals["soft_loss"] += float(soft.detach().cpu())
            totals["rank_loss"] += float(rank.detach().cpu())
            totals["prior_loss"] += float(prior_reg.detach().cpu())
            totals["entropy_loss"] += float(ent_reg.detach().cpu())

        metrics = evaluate(model, test_set, device, args.eval_batch_size)
        row = {
            "epoch": epoch,
            **{key: value / args.steps_per_epoch for key, value in totals.items()},
            **metrics,
        }
        write_metrics(metrics_path, row)
        print(
            f"epoch={epoch:03d} "
            f"loss={row['total_loss']:.4f} soft={row['soft_loss']:.4f} "
            f"rank={row['rank_loss']:.4f} prior={row['prior_loss']:.4f} "
            f"ent={row['entropy_loss']:.4f} acc={row['acc_hungarian']:.4f} "
            f"nmi={row['nmi']:.4f} ari={row['ari']:.4f}"
        )

    print(f"saved metrics: {metrics_path}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
