from __future__ import annotations

import argparse
from pathlib import Path

from qpinn.config import QPINNConfig
from qpinn.qpinn_trainer import QPINNTrainer


def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    default_ttn = here.parent / "30 - TTN Portfolio and Global Markets"
    default_out = here / "outputs"
    defaults = QPINNConfig()

    parser = argparse.ArgumentParser(
        description="Run QPINN vs TTN free-energy comparison with Kahler natural gradient."
    )
    parser.add_argument("--ttn-folder", type=str, default=str(default_ttn))
    parser.add_argument("--output-dir", type=str, default=str(default_out))
    parser.add_argument("--market", type=str, default=defaults.market)
    parser.add_argument("--temperature", type=float, default=defaults.temperature)
    parser.add_argument("--n-max", type=int, default=defaults.n_max)
    parser.add_argument("--hidden-dim", type=int, default=defaults.hidden_dim)
    parser.add_argument("--n-layers", type=int, default=defaults.n_layers)
    parser.add_argument("--pretrain-steps", type=int, default=defaults.pretrain_steps)
    parser.add_argument("--train-steps", type=int, default=defaults.train_steps)
    parser.add_argument("--batch-size", type=int, default=defaults.train_batch_size)
    parser.add_argument("--natural-lr", type=float, default=defaults.natural_lr)
    parser.add_argument("--damping", type=float, default=defaults.damping)
    parser.add_argument("--force-synthetic", action="store_true")
    parser.add_argument("--seed", type=int, default=defaults.seed)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    config = QPINNConfig(
        market=args.market,
        temperature=args.temperature,
        n_max=args.n_max,
        hidden_dim=args.hidden_dim,
        n_layers=args.n_layers,
        pretrain_steps=args.pretrain_steps,
        pretrain_batch_size=args.batch_size,
        train_steps=args.train_steps,
        train_batch_size=args.batch_size,
        natural_lr=args.natural_lr,
        damping=args.damping,
        force_synthetic_data=args.force_synthetic,
        seed=args.seed,
    )

    trainer = QPINNTrainer(
        ttn_folder=Path(args.ttn_folder),
        output_dir=Path(args.output_dir),
        config=config,
    )
    results = trainer.run()

    print("\n=== QPINN vs TTN ===")
    print(f"Market:       {results['market']}")
    print(f"Temperature:  {results['temperature']}")
    print(f"F_TTN:        {results['F_TTN']:.8f}")
    print(f"F_QPINN:      {results['F_QPINN']:.8f}")
    print(f"Improvement:  {results['improvement']:.8f}")
    print(f"F_QPINN <= F_TTN: {results['improved_or_equal']}")
    print(f"Model:        {results['model_path']}")
    print(f"History:      {results['history_path']}")
    print(f"Training plot:{results['training_plot_path']}")
    print(f"Comparison:   {results['comparison_plot_path']}")


if __name__ == "__main__":
    main()
