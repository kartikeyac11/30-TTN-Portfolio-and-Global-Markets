from __future__ import annotations

import argparse
from pathlib import Path

from qpinn import QuantumPINNTrainer, TrainConfig, build_system


SYSTEM_KEYS = ["ho_1d", "ho_2d", "anharmonic_1d", "box_3d", "hydrogen"]


def default_config(system_key: str) -> TrainConfig:
    cfg = TrainConfig()
    cfg.w_kahler = 0.08
    cfg.w_anchor = 0.35
    cfg.w_deg = 0.35
    cfg.w_order = 0.10

    if system_key in {"ho_2d", "box_3d"}:
        cfg.batch_interior = 256
        cfg.batch_boundary = 160
    if system_key == "ho_2d":
        cfg.lr = 8e-4
        cfg.batch_interior = 384
        cfg.batch_boundary = 192
        cfg.w_pde = 4.0
        cfg.w_norm = 0.05
        cfg.w_orth = 0.05
        cfg.w_kahler = 0.005
        cfg.w_anchor = 0.02
        cfg.w_deg = 0.10
        cfg.w_order = 0.02
    if system_key == "hydrogen":
        cfg.lr = 7e-4
        cfg.batch_interior = 320
        cfg.epochs = 3000
        cfg.w_kahler = 0.001
        cfg.w_anchor = 0.28
    if system_key == "anharmonic_1d":
        cfg.epochs = 2800
        cfg.w_order = 0.18
    if system_key == "box_3d":
        cfg.epochs = 3200
        cfg.lr = 8e-4
        cfg.w_norm = 0.85
        cfg.w_bc = 0.45
        cfg.w_kahler = 0.02
        cfg.w_anchor = 0.75
        cfg.w_deg = 0.60
    return cfg


def run_named(
    system_key: str,
    output_dir: str | Path | None = None,
    overrides: dict[str, float | int] | None = None,
    device: str = "auto",
) -> dict[str, object]:
    system = build_system(system_key)
    config = default_config(system_key)
    if overrides:
        for key, value in overrides.items():
            if value is None:
                continue
            if hasattr(config, key):
                setattr(config, key, value)

    output_path = Path(output_dir).resolve() if output_dir else Path.cwd().resolve() / "outputs"
    trainer = QuantumPINNTrainer(system=system, config=config, output_dir=output_path, device=device)
    metrics = trainer.train()
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Quantum PINNs for Schrödinger eigenproblems.")
    parser.add_argument("--system", required=True, choices=SYSTEM_KEYS, help="System key to train.")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Directory for artifacts.")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-interior", type=int, default=None)
    parser.add_argument("--batch-boundary", type=int, default=None)
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--depth", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--w-kahler", type=float, default=None)
    parser.add_argument("--w-anchor", type=float, default=None)
    parser.add_argument("--w-deg", type=float, default=None)
    parser.add_argument("--w-order", type=float, default=None)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    overrides = {
        "epochs": args.epochs,
        "batch_interior": args.batch_interior,
        "batch_boundary": args.batch_boundary,
        "hidden_dim": args.hidden_dim,
        "depth": args.depth,
        "lr": args.lr,
        "seed": args.seed,
        "w_kahler": args.w_kahler,
        "w_anchor": args.w_anchor,
        "w_deg": args.w_deg,
        "w_order": args.w_order,
    }
    metrics = run_named(
        system_key=args.system,
        output_dir=args.output_dir,
        overrides=overrides,
        device=args.device,
    )

    print("\nEnergy and fidelity summary")
    print("-" * 72)
    for row in metrics["state_rows"]:
        print(
            f"Level {int(row['level'])}: "
            f"E_learned={row['learned_energy']:.8f}, "
            f"E_exact={row['exact_energy']:.8f}, "
            f"|dE|={row['abs_energy_error']:.3e}, "
            f"fidelity={row['fidelity']:.6f}"
        )
    print("-" * 72)
    print(f"Average |dE|: {metrics['avg_energy_abs_error']:.6e}")
    print(f"Average state fidelity: {metrics['avg_state_fidelity']:.6f}")
    print(f"Average manifold fidelity: {metrics['avg_manifold_fidelity']:.6f}")
    print("-" * 72)
    print("Degeneracy-manifold summary")
    for row in metrics["manifold_rows"]:
        print(
            f"levels={row['levels']} (m={row['multiplicity']}): "
            f"E_mean={row['learned_energy_mean']:.8f} vs {row['exact_energy_mean']:.8f}, "
            f"|dE|_mean={row['abs_energy_error_mean']:.3e}, "
            f"manifold_fidelity={row['manifold_fidelity']:.6f}"
        )


if __name__ == "__main__":
    main()
