from __future__ import annotations

import json
from dataclasses import asdict
from itertools import permutations
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from .autodiff import batch_laplacian
from .config import TrainConfig
from .losses import kahler_regularization, overlap_matrix
from .model import ComplexPINN
from .systems import QuantumSystem


class QuantumPINNTrainer:
    def __init__(
        self,
        system: QuantumSystem,
        config: TrainConfig,
        output_dir: str | Path,
        device: str | torch.device | None = None,
    ):
        self.system = system
        self.config = config
        self.output_dir = Path(output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)

        if device is None or str(device) == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but no CUDA device is available.")

        torch.manual_seed(self.config.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.config.seed)

        self._exact_energies = self.system.exact_energies(self.config.n_states, self.device).detach()
        self._degeneracy_groups = self.system.degeneracy_groups(
            self.config.n_states,
            self.device,
            tol=self.config.deg_tol,
        )
        self._nondeg_pairs = self._build_nondegenerate_pairs(self._exact_energies)

    @staticmethod
    def _build_nondegenerate_pairs(exact_energies: torch.Tensor, tol: float = 1e-6) -> list[tuple[int, int]]:
        pairs: list[tuple[int, int]] = []
        n_states = exact_energies.numel()
        for i in range(n_states - 1):
            gap = torch.abs(exact_energies[i + 1] - exact_energies[i]).item()
            scale = max(1.0, abs(float(exact_energies[i].item())), abs(float(exact_energies[i + 1].item())))
            if gap > tol * scale:
                pairs.append((i, i + 1))
        return pairs

    def _apply_ansatz(self, x: torch.Tensor, psi_r: torch.Tensor, psi_i: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        psi_r, psi_i = self.system.enforce_envelope(x, psi_r, psi_i)
        factors = self.system.state_factors(x, self.config.n_states).to(device=x.device, dtype=x.dtype)
        return psi_r * factors, psi_i * factors

    def train(self) -> dict[str, object]:
        model = ComplexPINN(
            input_dim=self.system.dim,
            n_states=self.config.n_states,
            hidden_dim=self.config.hidden_dim,
            depth=self.config.depth,
        ).to(self.device)

        optimizer = torch.optim.AdamW(model.parameters(), lr=self.config.lr)
        history: dict[str, list[object]] = {
            "step": [],
            "loss_total": [],
            "loss_pde": [],
            "loss_norm": [],
            "loss_orth": [],
            "loss_bc": [],
            "loss_kahler": [],
            "loss_anchor": [],
            "loss_deg": [],
            "loss_order": [],
            "energies": [],
        }

        print(f"[{self.system.name}] Training on {self.device}")
        for step in range(1, self.config.epochs + 1):
            optimizer.zero_grad(set_to_none=True)
            loss_map, energies = self._compute_losses(model)
            loss_map["total"].backward()
            nn.utils.clip_grad_norm_(model.parameters(), self.config.grad_clip)
            optimizer.step()

            if step % self.config.log_every == 0 or step == 1 or step == self.config.epochs:
                history["step"].append(step)
                history["loss_total"].append(float(loss_map["total"].detach().cpu().item()))
                history["loss_pde"].append(float(loss_map["pde"].detach().cpu().item()))
                history["loss_norm"].append(float(loss_map["norm"].detach().cpu().item()))
                history["loss_orth"].append(float(loss_map["orth"].detach().cpu().item()))
                history["loss_bc"].append(float(loss_map["bc"].detach().cpu().item()))
                history["loss_kahler"].append(float(loss_map["kahler"].detach().cpu().item()))
                history["loss_anchor"].append(float(loss_map["anchor"].detach().cpu().item()))
                history["loss_deg"].append(float(loss_map["deg"].detach().cpu().item()))
                history["loss_order"].append(float(loss_map["order"].detach().cpu().item()))
                history["energies"].append([float(e) for e in energies.detach().cpu().tolist()])
                energies_txt = ", ".join(f"{float(e): .6f}" for e in energies.detach().cpu())
                print(
                    f"  step={step:05d}  total={loss_map['total'].item():.6e}  "
                    f"pde={loss_map['pde'].item():.3e}  anchor={loss_map['anchor'].item():.3e}  "
                    f"deg={loss_map['deg'].item():.3e}  E=[{energies_txt}]"
                )

        metrics = self._evaluate(model)
        self._save_artifacts(model, history, metrics)
        self._plot_losses(history)
        self._plot_eigenfunction_comparison(model, metrics["state_alignment"])
        return metrics

    def _compute_losses(self, model: ComplexPINN) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        x = self.system.sample_interior(self.config.batch_interior, self.device)
        x.requires_grad_(True)
        psi_r, psi_i = model(x)
        psi_r, psi_i = self._apply_ansatz(x, psi_r, psi_i)

        lap_r = batch_laplacian(psi_r, x)
        lap_i = batch_laplacian(psi_i, x)
        potential = self.system.potential(x).unsqueeze(1)

        h_psi_r = -0.5 * lap_r + potential * psi_r
        h_psi_i = -0.5 * lap_i + potential * psi_i

        psi = torch.complex(psi_r, psi_i)
        h_psi = torch.complex(h_psi_r, h_psi_i)
        overlap = overlap_matrix(psi, self.system.volume)
        norms = torch.real(torch.diag(overlap))

        weight = self.system.volume / float(self.config.batch_interior)
        numerators = weight * torch.real(torch.sum(torch.conj(psi) * h_psi, dim=0))
        energies = numerators / (norms + self.config.eps)

        residual = h_psi - psi * energies.unsqueeze(0)
        pde_loss = torch.mean(torch.abs(residual).pow(2))

        norm_loss = torch.mean((norms - 1.0).pow(2))
        off_diag = overlap - torch.diag(torch.diag(overlap))
        orth_loss = torch.mean(torch.abs(off_diag).pow(2))

        xb = self.system.sample_boundary(self.config.batch_boundary, self.device)
        psi_r_b, psi_i_b = model(xb)
        psi_r_b, psi_i_b = self._apply_ansatz(xb, psi_r_b, psi_i_b)
        bc_loss = torch.mean(psi_r_b.pow(2) + psi_i_b.pow(2))

        xa, targets = self.system.anchor_spec(self.device, self.config.n_states)
        psi_r_a, psi_i_a = model(xa)
        psi_r_a, psi_i_a = self._apply_ansatz(xa, psi_r_a, psi_i_a)
        idx = torch.arange(self.config.n_states, device=self.device)
        diag_real = psi_r_a[idx, idx]
        diag_imag = psi_i_a[idx, idx]
        anchor_self = torch.mean((diag_real - targets.to(self.device, dtype=diag_real.dtype)).pow(2) + diag_imag.pow(2))
        cross_mask = ~torch.eye(self.config.n_states, dtype=torch.bool, device=self.device)
        cross_penalty = torch.mean(psi_r_a[cross_mask].pow(2) + psi_i_a[cross_mask].pow(2))
        anchor_loss = anchor_self + 0.25 * cross_penalty

        deg_loss = torch.zeros((), device=self.device, dtype=energies.dtype)
        n_deg_groups = 0
        for group in self._degeneracy_groups:
            if len(group) <= 1:
                continue
            idx_tensor = torch.tensor(group, device=self.device)
            deg_loss = deg_loss + torch.var(energies[idx_tensor], unbiased=False)
            n_deg_groups += 1
        if n_deg_groups > 0:
            deg_loss = deg_loss / float(n_deg_groups)

        order_loss = torch.zeros((), device=self.device, dtype=energies.dtype)
        if self._nondeg_pairs:
            penalties: list[torch.Tensor] = []
            for i, j in self._nondeg_pairs:
                gap = torch.abs(self._exact_energies[j] - self._exact_energies[i]).detach()
                margin = 0.02 * torch.clamp(gap, min=0.2)
                penalties.append(torch.relu(energies[i] - energies[j] + margin).pow(2))
            order_loss = torch.mean(torch.stack(penalties))

        kahler_loss = kahler_regularization(overlap, eps=self.config.eps)

        total_loss = (
            self.config.w_pde * pde_loss
            + self.config.w_norm * norm_loss
            + self.config.w_orth * orth_loss
            + self.config.w_bc * bc_loss
            + self.config.w_kahler * kahler_loss
            + self.config.w_anchor * anchor_loss
            + self.config.w_deg * deg_loss
            + self.config.w_order * order_loss
        )

        return {
            "total": total_loss,
            "pde": pde_loss,
            "norm": norm_loss,
            "orth": orth_loss,
            "bc": bc_loss,
            "kahler": kahler_loss,
            "anchor": anchor_loss,
            "deg": deg_loss,
            "order": order_loss,
        }, energies

    def _estimate_energies(self, model: ComplexPINN, n_points: int | None = None) -> torch.Tensor:
        n = n_points or max(self.config.batch_interior, 3000)
        x = self.system.sample_interior(n, self.device)
        x.requires_grad_(True)
        psi_r, psi_i = model(x)
        psi_r, psi_i = self._apply_ansatz(x, psi_r, psi_i)
        lap_r = batch_laplacian(psi_r, x)
        lap_i = batch_laplacian(psi_i, x)
        potential = self.system.potential(x).unsqueeze(1)
        h_psi_r = -0.5 * lap_r + potential * psi_r
        h_psi_i = -0.5 * lap_i + potential * psi_i
        psi = torch.complex(psi_r, psi_i)
        h_psi = torch.complex(h_psi_r, h_psi_i)
        overlap = overlap_matrix(psi, self.system.volume)
        norms = torch.real(torch.diag(overlap))
        weight = self.system.volume / float(n)
        numerators = weight * torch.real(torch.sum(torch.conj(psi) * h_psi, dim=0))
        energies = numerators / (norms + self.config.eps)
        return energies.detach()

    def _fidelity_matrix(self, psi_pred: torch.Tensor, psi_exact: torch.Tensor) -> torch.Tensor:
        n_states = psi_pred.shape[1]
        weight = self.system.volume / float(psi_pred.shape[0])
        pred_norm = weight * torch.real(torch.sum(torch.conj(psi_pred) * psi_pred, dim=0))
        exact_norm = weight * torch.real(torch.sum(torch.conj(psi_exact) * psi_exact, dim=0))

        fidelity = torch.zeros((n_states, n_states), device=psi_pred.device)
        for i in range(n_states):
            for j in range(n_states):
                inner = weight * torch.sum(torch.conj(psi_pred[:, i]) * psi_exact[:, j])
                fidelity[i, j] = (torch.abs(inner).pow(2) / (pred_norm[i] * exact_norm[j] + self.config.eps)).real
        return fidelity

    @staticmethod
    def _inv_sqrt_hermitian(mat: torch.Tensor, eps: float) -> torch.Tensor:
        eigvals, eigvecs = torch.linalg.eigh(0.5 * (mat + mat.conj().transpose(0, 1)))
        eigvals = torch.clamp(eigvals.real, min=eps)
        inv_diag = torch.diag(1.0 / torch.sqrt(eigvals)).to(dtype=eigvecs.dtype)
        inv_sqrt = eigvecs @ inv_diag @ eigvecs.conj().transpose(0, 1)
        return inv_sqrt

    def _subspace_fidelity(self, psi_pred_group: torch.Tensor, psi_exact_group: torch.Tensor) -> torch.Tensor:
        k = psi_pred_group.shape[1]
        weight = self.system.volume / float(psi_pred_group.shape[0])
        g_pred = weight * (psi_pred_group.conj().transpose(0, 1) @ psi_pred_group)
        g_exact = weight * (psi_exact_group.conj().transpose(0, 1) @ psi_exact_group)
        cross = weight * (psi_pred_group.conj().transpose(0, 1) @ psi_exact_group)

        inv_sqrt_pred = self._inv_sqrt_hermitian(g_pred, eps=self.config.eps)
        inv_sqrt_exact = self._inv_sqrt_hermitian(g_exact, eps=self.config.eps)
        corr = inv_sqrt_pred @ cross @ inv_sqrt_exact
        svals = torch.linalg.svdvals(corr)
        svals = torch.clamp(svals.real, min=0.0, max=1.0)
        return torch.mean(svals.pow(2)).real if k > 0 else torch.tensor(0.0, device=self.device)

    def _best_assignment(self, fidelity: torch.Tensor) -> tuple[list[int], float]:
        n_states = fidelity.shape[0]
        best_perm: tuple[int, ...] | None = None
        best_score = -1.0
        for perm in permutations(range(n_states)):
            score = sum(float(fidelity[p_idx, ex_idx].item()) for p_idx, ex_idx in enumerate(perm))
            if score > best_score:
                best_score = score
                best_perm = perm
        assert best_perm is not None

        # pred_to_exact[pred_idx] = exact_idx
        pred_to_exact = list(best_perm)
        exact_to_pred = [0] * n_states
        for pred_idx, exact_idx in enumerate(pred_to_exact):
            exact_to_pred[exact_idx] = pred_idx
        return exact_to_pred, best_score / n_states

    def _manifold_rows(
        self,
        learned_energies: torch.Tensor,
        exact_energies: torch.Tensor,
        exact_to_pred: list[int],
        psi_pred: torch.Tensor,
        psi_exact: torch.Tensor,
    ) -> list[dict[str, float | int | str]]:
        rows: list[dict[str, float | int | str]] = []
        for group in self._degeneracy_groups:
            pred_group = [exact_to_pred[idx] for idx in group]
            ex_idx_tensor = torch.tensor(group, device=self.device)
            pr_idx_tensor = torch.tensor(pred_group, device=self.device)

            e_pred = learned_energies[pr_idx_tensor]
            e_exact = exact_energies[ex_idx_tensor]
            e_err = torch.mean(torch.abs(e_pred - e_exact))

            if len(group) == 1:
                fidelity_value = self._fidelity_matrix(psi_pred[:, pr_idx_tensor], psi_exact[:, ex_idx_tensor])[0, 0]
            else:
                fidelity_value = self._subspace_fidelity(psi_pred[:, pr_idx_tensor], psi_exact[:, ex_idx_tensor])

            label = ",".join(str(g + 1) for g in group)
            rows.append(
                {
                    "levels": label,
                    "multiplicity": len(group),
                    "learned_energy_mean": float(torch.mean(e_pred).detach().cpu().item()),
                    "exact_energy_mean": float(torch.mean(e_exact).detach().cpu().item()),
                    "abs_energy_error_mean": float(e_err.detach().cpu().item()),
                    "manifold_fidelity": float(fidelity_value.detach().cpu().item()),
                }
            )
        return rows

    def _evaluate(self, model: ComplexPINN) -> dict[str, object]:
        model.eval()
        with torch.no_grad():
            x_eval = self.system.sample_interior(self.config.eval_points, self.device)
            psi_r, psi_i = model(x_eval)
            psi_r, psi_i = self._apply_ansatz(x_eval, psi_r, psi_i)
            psi_pred = torch.complex(psi_r, psi_i)
            psi_exact = self.system.exact_wavefunctions(x_eval, self.config.n_states)

        learned_energies = self._estimate_energies(model).to(self.device)
        exact_energies = self._exact_energies
        fidelity = self._fidelity_matrix(psi_pred, psi_exact)
        exact_to_pred, avg_state_fidelity = self._best_assignment(fidelity)

        learned_matched = torch.stack([learned_energies[idx] for idx in exact_to_pred], dim=0)
        abs_error = torch.abs(learned_matched - exact_energies)

        state_rows: list[dict[str, float]] = []
        for exact_idx in range(self.config.n_states):
            pred_idx = exact_to_pred[exact_idx]
            state_rows.append(
                {
                    "level": float(exact_idx + 1),
                    "learned_energy": float(learned_energies[pred_idx].detach().cpu().item()),
                    "exact_energy": float(exact_energies[exact_idx].detach().cpu().item()),
                    "abs_energy_error": float(abs_error[exact_idx].detach().cpu().item()),
                    "fidelity": float(fidelity[pred_idx, exact_idx].detach().cpu().item()),
                }
            )

        manifold_rows = self._manifold_rows(
            learned_energies=learned_energies,
            exact_energies=exact_energies,
            exact_to_pred=exact_to_pred,
            psi_pred=psi_pred,
            psi_exact=psi_exact,
        )
        avg_manifold_fidelity = float(
            sum(float(row["manifold_fidelity"]) for row in manifold_rows) / max(len(manifold_rows), 1)
        )

        model.train()
        summary = {
            "system": self.system.name,
            "device": str(self.device),
            "avg_energy_abs_error": float(abs_error.mean().detach().cpu().item()),
            "avg_fidelity": float(avg_manifold_fidelity),
            "avg_state_fidelity": float(avg_state_fidelity),
            "avg_manifold_fidelity": float(avg_manifold_fidelity),
            "state_rows": state_rows,
            "manifold_rows": manifold_rows,
            "degeneracy_groups": self._degeneracy_groups,
            "state_alignment": exact_to_pred,
            "learned_energies_raw": [float(v) for v in learned_energies.detach().cpu().tolist()],
            "exact_energies_raw": [float(v) for v in exact_energies.detach().cpu().tolist()],
        }
        print(
            f"[{self.system.name}] avg |E_pred - E_exact| = {summary['avg_energy_abs_error']:.6e}, "
            f"state fidelity = {summary['avg_state_fidelity']:.6f}, "
            f"manifold fidelity = {summary['avg_manifold_fidelity']:.6f}"
        )
        return summary

    def _save_artifacts(self, model: ComplexPINN, history: dict[str, list[object]], metrics: dict[str, object]) -> None:
        model_path = self.output_dir / "model.pt"
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "system_key": self.system.key,
                "config": asdict(self.config),
                "metrics": metrics,
            },
            model_path,
        )

        history_path = self.output_dir / "history.json"
        history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

        metrics_path = self.output_dir / "metrics.json"
        metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

        csv_path = self.output_dir / "energy_comparison.csv"
        rows = ["level,learned_energy,exact_energy,abs_energy_error,fidelity"]
        for row in metrics["state_rows"]:
            rows.append(
                f"{int(row['level'])},{row['learned_energy']:.10f},{row['exact_energy']:.10f},"
                f"{row['abs_energy_error']:.10f},{row['fidelity']:.10f}"
            )
        csv_path.write_text("\n".join(rows), encoding="utf-8")

        manifold_path = self.output_dir / "manifold_comparison.csv"
        manifold_rows = ["levels,multiplicity,learned_energy_mean,exact_energy_mean,abs_energy_error_mean,manifold_fidelity"]
        for row in metrics["manifold_rows"]:
            manifold_rows.append(
                f"\"{row['levels']}\",{int(row['multiplicity'])},"
                f"{row['learned_energy_mean']:.10f},{row['exact_energy_mean']:.10f},"
                f"{row['abs_energy_error_mean']:.10f},{row['manifold_fidelity']:.10f}"
            )
        manifold_path.write_text("\n".join(manifold_rows), encoding="utf-8")

    def _plot_losses(self, history: dict[str, list[object]]) -> None:
        if not history["step"]:
            return
        steps = history["step"]
        plt.figure(figsize=(8, 5))
        plt.plot(steps, history["loss_total"], label="Total")
        plt.plot(steps, history["loss_pde"], label="PDE")
        plt.plot(steps, history["loss_norm"], label="Norm")
        plt.plot(steps, history["loss_orth"], label="Orth")
        plt.plot(steps, history["loss_bc"], label="Boundary")
        plt.plot(steps, history["loss_kahler"], label="Kahler")
        plt.plot(steps, history["loss_anchor"], label="Anchor")
        plt.plot(steps, history["loss_deg"], label="Degeneracy")
        plt.plot(steps, history["loss_order"], label="Ordering")
        plt.yscale("log")
        plt.xlabel("Training step")
        plt.ylabel("Loss")
        plt.title(f"{self.system.name} losses")
        plt.legend()
        plt.tight_layout()
        plt.savefig(self.output_dir / "losses.png", dpi=150)
        plt.close()

    def _plot_eigenfunction_comparison(self, model: ComplexPINN, exact_to_pred: list[int]) -> None:
        model.eval()
        with torch.no_grad():
            x_line, axis, axis_label = self.system.line_slice(self.config.line_points, self.device)
            psi_r, psi_i = model(x_line)
            psi_r, psi_i = self._apply_ansatz(x_line, psi_r, psi_i)
            pred_line = torch.complex(psi_r, psi_i)
            exact_line = self.system.exact_wavefunctions(x_line, self.config.n_states)

        axis_np = axis.detach().cpu().numpy()
        fig, axes = plt.subplots(self.config.n_states, 1, figsize=(9, 2.6 * self.config.n_states), sharex=True)
        if self.config.n_states == 1:
            axes = [axes]

        for exact_idx, ax in enumerate(axes):
            pred_idx = exact_to_pred[exact_idx]
            pred_state = pred_line[:, pred_idx]
            exact_state = exact_line[:, exact_idx]

            inner = torch.sum(torch.conj(exact_state) * pred_state)
            if torch.abs(inner) > self.config.eps:
                phase = inner / torch.abs(inner)
                pred_state = pred_state * torch.conj(phase)

            ax.plot(axis_np, exact_state.real.detach().cpu().numpy(), label="Exact Re(psi)", linewidth=1.6)
            ax.plot(axis_np, pred_state.real.detach().cpu().numpy(), "--", label="Learned Re(psi)", linewidth=1.4)
            ax.plot(axis_np, pred_state.imag.detach().cpu().numpy(), ":", label="Learned Im(psi)", linewidth=1.0)
            ax.set_ylabel(f"n={exact_idx}")
            ax.grid(alpha=0.25)

        axes[0].legend(loc="upper right", ncol=3, fontsize=8)
        axes[-1].set_xlabel(axis_label)
        fig.suptitle(f"{self.system.name}: learned vs exact eigenfunctions", y=0.995)
        fig.tight_layout()
        fig.savefig(self.output_dir / "eigenfunctions_comparison.png", dpi=150)
        plt.close(fig)

        model.train()
