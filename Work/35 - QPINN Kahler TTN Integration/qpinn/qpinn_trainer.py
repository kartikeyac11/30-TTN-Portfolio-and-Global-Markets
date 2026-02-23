from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from .config import QPINNConfig
from .free_energy import FreeEnergyFunctional
from .integration_with_ttn import TTNArtifacts, TTNIntegration
from .kahler_geometry import KahlerGeometry
from .natural_gradient import NaturalGradientOptimizer
from .neural_wavefunction import NeuralWavefunction
from .ttn_initializer import TTNInitializer
from .visualization import QPINNPlotter


class QPINNTrainer:
    def __init__(
        self,
        ttn_folder: str | Path,
        output_dir: str | Path,
        config: QPINNConfig,
        device: torch.device | None = None,
    ):
        self.ttn_folder = Path(ttn_folder).resolve()
        self.output_dir = Path(output_dir).resolve()
        self.config = config
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self._set_seed(self.config.seed)

    @staticmethod
    def _set_seed(seed: int) -> None:
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def run(self) -> Dict[str, float | bool | str]:
        print("[QPINNTrainer] Loading TTN artifacts...")
        ttn_data = TTNIntegration(device=self.device).load_existing_ttn(
            folder_path=self.ttn_folder,
            market=self.config.market,
            temperature=self.config.temperature,
            n_max=self.config.n_max,
            force_synthetic_data=self.config.force_synthetic_data,
        )

        model = NeuralWavefunction(
            input_dim=ttn_data.h.numel(),
            hidden_dim=self.config.hidden_dim,
            n_layers=self.config.n_layers,
        ).to(self.device)
        total_params = sum(p.numel() for p in model.parameters())
        print(f"[QPINNTrainer] Model parameters: {total_params:,}")

        initializer = TTNInitializer(
            input_dim=ttn_data.h.numel(),
            grid_size=128,
            device=self.device,
        )

        print("[QPINNTrainer] TTN pretraining...")
        pretrain_history = initializer.pretrain(
            model=model,
            ttn_marginals=ttn_data.marginals,
            steps=self.config.pretrain_steps,
            batch_size=self.config.pretrain_batch_size,
            lr=self.config.pretrain_lr,
            grad_clip=self.config.grad_clip,
            target_mse=self.config.pretrain_target_mse,
            max_steps=self.config.pretrain_max_steps,
        )
        final_pretrain_loss = float(pretrain_history["loss"][-1])
        print(f"[QPINNTrainer] Final pretraining MSE: {final_pretrain_loss:.10f}")
        if final_pretrain_loss > self.config.pretrain_target_mse:
            raise RuntimeError(
                f"TTN initialization failed target MSE: {final_pretrain_loss:.10f} > {self.config.pretrain_target_mse:.1e}"
            )

        functional = FreeEnergyFunctional(
            J=ttn_data.J,
            h=ttn_data.h,
            temperature=self.config.temperature,
            device=self.device,
        )
        geometry = KahlerGeometry(regularization=self.config.metric_regularization)
        optimizer = NaturalGradientOptimizer(
            model=model,
            geometry=geometry,
            lr=self.config.natural_lr,
            damping=self.config.damping,
            grad_clip=self.config.grad_clip,
        )

        history: Dict[str, List[float]] = {
            "objective": [],
            "free_energy": [],
            "energy": [],
            "entropy": [],
            "grad_norm": [],
            "step_norm": [],
            "metric_condition": [],
            "pretrain_loss": pretrain_history["loss"],
        }

        initial_eval = self._estimate_free_energy(functional, model, initializer)
        print(
            "[QPINNTrainer] Initial estimate: "
            f"F={initial_eval['free_energy']:.6f}, E={initial_eval['energy']:.6f}, S={initial_eval['entropy']:.6f}"
        )

        print("[QPINNTrainer] Natural gradient optimization...")
        for step in range(self.config.train_steps):
            samples, _ = initializer.sample_batch(self.config.train_batch_size)
            objective, F, E, S, _ = functional.compute_training_objective(model, samples)
            stats = optimizer.step(loss=objective, metric_inputs=samples)

            history["objective"].append(float(objective.item()))
            history["free_energy"].append(float(F.item()))
            history["energy"].append(float(E.item()))
            history["entropy"].append(float(S.item()))
            history["grad_norm"].append(stats["grad_norm"])
            history["step_norm"].append(stats["step_norm"])
            history["metric_condition"].append(stats["metric_condition"])

            if (step + 1) % 50 == 0 or step == 0:
                print(
                    f"[QPINNTrainer] Step {step + 1:04d}/{self.config.train_steps}  "
                    f"L={objective.item():.6f}  F={F.item():.6f}  E={E.item():.6f}  S={S.item():.6f}  "
                    f"|g|={stats['grad_norm']:.4f}  cond={stats['metric_condition']:.2e}  "
                    f"metric={stats['metric_type']}"
                )

        final_eval = self._estimate_free_energy(functional, model, initializer)
        F_ttn = float(ttn_data.free_energy)
        F_qpinn = float(final_eval["free_energy"])
        improvement = F_ttn - F_qpinn
        improved = F_qpinn <= F_ttn

        results = {
            "market": self.config.market,
            "temperature": self.config.temperature,
            "F_TTN": F_ttn,
            "F_QPINN": F_qpinn,
            "improvement": improvement,
            "improved_or_equal": bool(improved),
            "device": str(self.device),
            "model_path": str(self.output_dir / self.config.model_file),
            "history_path": str(self.output_dir / self.config.history_file),
        }

        self._save_outputs(model=model, ttn_data=ttn_data, history=history, results=results)
        plot_paths = self._generate_plots(history=history, results=results)
        results.update(plot_paths)
        self._refresh_history_results(results)
        return results

    def _estimate_free_energy(
        self,
        functional: FreeEnergyFunctional,
        model: NeuralWavefunction,
        initializer: TTNInitializer,
    ) -> Dict[str, float]:
        F_values: List[float] = []
        E_values: List[float] = []
        S_values: List[float] = []
        with torch.no_grad():
            for _ in range(self.config.eval_batches):
                samples, _ = initializer.sample_batch(self.config.eval_batch_size)
                F, E, S, _ = functional.compute_free_energy(model, samples)
                F_values.append(float(F.item()))
                E_values.append(float(E.item()))
                S_values.append(float(S.item()))

        return {
            "free_energy": float(np.mean(F_values)),
            "energy": float(np.mean(E_values)),
            "entropy": float(np.mean(S_values)),
        }

    def _save_outputs(
        self,
        model: NeuralWavefunction,
        ttn_data: TTNArtifacts,
        history: Dict[str, List[float]],
        results: Dict[str, float | bool | str],
    ) -> None:
        model_path = self.output_dir / self.config.model_file
        payload = {
            "model_state_dict": model.state_dict(),
            "config": asdict(self.config),
            "results": results,
            "ttn_free_energy": ttn_data.free_energy,
            "ttn_market": ttn_data.market,
            "ttn_temperature": ttn_data.temperature,
            "J_shape": tuple(ttn_data.J.shape),
            "h_shape": tuple(ttn_data.h.shape),
        }
        torch.save(payload, model_path)

        history_path = self.output_dir / self.config.history_file
        serializable = {
            "config": asdict(self.config),
            "results": results,
            "history": history,
        }
        history_path.write_text(json.dumps(serializable, indent=2), encoding="utf-8")

    def _generate_plots(
        self,
        history: Dict[str, List[float]],
        results: Dict[str, float | bool | str],
    ) -> Dict[str, str]:
        plotter = QPINNPlotter(self.output_dir)
        training_plot = plotter.plot_training_curves(
            history=history,
            market=str(results["market"]),
            temperature=float(results["temperature"]),
        )
        comparison_plot = plotter.plot_ttn_vs_qpinn(
            F_ttn=float(results["F_TTN"]),
            F_qpinn=float(results["F_QPINN"]),
            market=str(results["market"]),
            temperature=float(results["temperature"]),
        )
        return {
            "training_plot_path": training_plot,
            "comparison_plot_path": comparison_plot,
        }

    def _refresh_history_results(self, results: Dict[str, float | bool | str]) -> None:
        history_path = self.output_dir / self.config.history_file
        if not history_path.exists():
            return
        payload = json.loads(history_path.read_text(encoding="utf-8"))
        payload["results"] = results
        history_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
