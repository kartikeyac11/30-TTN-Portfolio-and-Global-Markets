from __future__ import annotations

import math
from itertools import product

import torch


def _physicists_hermite(n: int, x: torch.Tensor) -> torch.Tensor:
    if n == 0:
        return torch.ones_like(x)
    if n == 1:
        return 2.0 * x
    h_nm2 = torch.ones_like(x)
    h_nm1 = 2.0 * x
    for k in range(1, n):
        h_n = 2.0 * x * h_nm1 - 2.0 * k * h_nm2
        h_nm2, h_nm1 = h_nm1, h_n
    return h_nm1


def _ho_1d_wavefunction(n: int, x: torch.Tensor, omega: float = 1.0) -> torch.Tensor:
    xi = math.sqrt(omega) * x
    normalization = (omega / math.pi) ** 0.25 / math.sqrt((2.0**n) * math.factorial(n))
    return normalization * _physicists_hermite(n, xi) * torch.exp(-0.5 * omega * x.pow(2))


def _generalized_laguerre(k: int, alpha: float, x: torch.Tensor) -> torch.Tensor:
    if k == 0:
        return torch.ones_like(x)
    if k == 1:
        return 1.0 + alpha - x
    l_nm2 = torch.ones_like(x)
    l_nm1 = 1.0 + alpha - x
    for n in range(2, k + 1):
        l_n = ((2 * n - 1 + alpha - x) * l_nm1 - (n - 1 + alpha) * l_nm2) / n
        l_nm2, l_nm1 = l_nm1, l_n
    return l_nm1


class QuantumSystem:
    def __init__(self, key: str, name: str, dim: int, low: list[float], high: list[float], volume: float):
        self.key = key
        self.name = name
        self.dim = dim
        self.low = torch.tensor(low, dtype=torch.float32)
        self.high = torch.tensor(high, dtype=torch.float32)
        self.volume = float(volume)

    def sample_interior(self, n: int, device: torch.device) -> torch.Tensor:
        low = self.low.to(device)
        high = self.high.to(device)
        return low + (high - low) * torch.rand((n, self.dim), device=device)

    def sample_boundary(self, n: int, device: torch.device) -> torch.Tensor:
        x = self.sample_interior(n, device)
        side = torch.randint(0, 2, (n,), device=device)
        dim_index = torch.randint(0, self.dim, (n,), device=device)
        for d in range(self.dim):
            mask = dim_index == d
            if not torch.any(mask):
                continue
            x[mask, d] = torch.where(
                side[mask] == 0,
                self.low[d].to(device),
                self.high[d].to(device),
            )
        return x

    def potential(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def enforce_envelope(self, x: torch.Tensor, psi_r: torch.Tensor, psi_i: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return psi_r, psi_i

    def state_factors(self, x: torch.Tensor, n_states: int) -> torch.Tensor:
        center = 0.5 * (self.low.to(x.device) + self.high.to(x.device))
        half = 0.5 * (self.high.to(x.device) - self.low.to(x.device))
        half = torch.clamp(half, min=1e-6)
        x_norm = (x - center) / half

        columns: list[torch.Tensor] = [torch.ones((x.shape[0],), device=x.device, dtype=x.dtype)]
        if n_states >= 2:
            columns.append(x_norm[:, 0])
        if n_states >= 3:
            if self.dim > 1:
                columns.append(x_norm[:, 1])
            else:
                columns.append(x_norm[:, 0].pow(2) - 0.5)
        for idx in range(3, n_states):
            dim_idx = idx % self.dim
            poly_order = 1 + (idx // self.dim)
            columns.append(x_norm[:, dim_idx].pow(poly_order))
        return torch.stack(columns[:n_states], dim=1)

    def anchor_spec(self, device: torch.device, n_states: int) -> tuple[torch.Tensor, torch.Tensor]:
        frac = torch.linspace(0.25, 0.75, n_states, device=device, dtype=torch.float32)
        points = self.low.to(device) + frac.unsqueeze(1) * (self.high.to(device) - self.low.to(device))
        targets = torch.full((n_states,), 0.30, device=device, dtype=torch.float32)
        return points, targets

    def exact_energies(self, n_states: int, device: torch.device) -> torch.Tensor:
        raise NotImplementedError

    def exact_wavefunctions(self, x: torch.Tensor, n_states: int) -> torch.Tensor:
        raise NotImplementedError

    def line_slice(self, n_points: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, str]:
        raise NotImplementedError

    def degeneracy_groups(self, n_states: int, device: torch.device, tol: float = 1e-4) -> list[list[int]]:
        energies = self.exact_energies(n_states, device=device).detach().cpu().tolist()
        groups: list[list[int]] = []
        for idx, energy in enumerate(energies):
            if not groups:
                groups.append([idx])
                continue
            leader = groups[-1][0]
            leader_energy = energies[leader]
            scale = max(1.0, abs(leader_energy), abs(energy))
            if abs(energy - leader_energy) <= tol * scale:
                groups[-1].append(idx)
            else:
                groups.append([idx])
        return groups


class HarmonicOscillator1D(QuantumSystem):
    def __init__(self, x_max: float = 6.0, omega: float = 1.0):
        super().__init__(
            key="ho_1d",
            name="1D Quantum Harmonic Oscillator",
            dim=1,
            low=[-x_max],
            high=[x_max],
            volume=2.0 * x_max,
        )
        self.x_max = x_max
        self.omega = omega

    def sample_boundary(self, n: int, device: torch.device) -> torch.Tensor:
        half = n // 2
        left = torch.full((half, 1), -self.x_max, device=device)
        right = torch.full((n - half, 1), self.x_max, device=device)
        return torch.cat([left, right], dim=0)

    def potential(self, x: torch.Tensor) -> torch.Tensor:
        return 0.5 * (self.omega**2) * x[:, 0].pow(2)

    def enforce_envelope(self, x: torch.Tensor, psi_r: torch.Tensor, psi_i: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        envelope = torch.exp(-0.5 * self.omega * x[:, 0:1].pow(2))
        return psi_r * envelope, psi_i * envelope

    def state_factors(self, x: torch.Tensor, n_states: int) -> torch.Tensor:
        x0 = x[:, 0] / max(self.x_max, 1e-6)
        columns = [torch.ones_like(x0)]
        if n_states >= 2:
            columns.append(x0)
        if n_states >= 3:
            columns.append(x0.pow(2) - 0.4)
        for idx in range(3, n_states):
            columns.append(x0.pow(idx))
        return torch.stack(columns[:n_states], dim=1)

    def anchor_spec(self, device: torch.device, n_states: int) -> tuple[torch.Tensor, torch.Tensor]:
        points = torch.tensor([[0.0], [1.1], [2.0]], device=device, dtype=torch.float32)
        if n_states > 3:
            extra = torch.linspace(-2.5, 2.5, n_states - 3, device=device).unsqueeze(1)
            points = torch.cat([points, extra], dim=0)
        targets = torch.full((n_states,), 0.30, device=device, dtype=torch.float32)
        return points[:n_states], targets[:n_states]

    def exact_energies(self, n_states: int, device: torch.device) -> torch.Tensor:
        energies = [self.omega * (n + 0.5) for n in range(n_states)]
        return torch.tensor(energies, device=device, dtype=torch.float32)

    def exact_wavefunctions(self, x: torch.Tensor, n_states: int) -> torch.Tensor:
        x1 = x[:, 0]
        states = [_ho_1d_wavefunction(n, x1, self.omega) for n in range(n_states)]
        real_part = torch.stack(states, dim=1)
        return torch.complex(real_part, torch.zeros_like(real_part))

    def line_slice(self, n_points: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, str]:
        axis = torch.linspace(-self.x_max, self.x_max, n_points, device=device)
        return axis[:, None], axis, "x"


class HarmonicOscillator2D(QuantumSystem):
    def __init__(self, x_max: float = 5.0, omega: float = 1.0):
        super().__init__(
            key="ho_2d",
            name="2D Quantum Harmonic Oscillator",
            dim=2,
            low=[-x_max, -x_max],
            high=[x_max, x_max],
            volume=(2.0 * x_max) ** 2,
        )
        self.x_max = x_max
        self.omega = omega
        self.basis = [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)]

    def potential(self, x: torch.Tensor) -> torch.Tensor:
        return 0.5 * (self.omega**2) * (x[:, 0].pow(2) + x[:, 1].pow(2))

    def enforce_envelope(self, x: torch.Tensor, psi_r: torch.Tensor, psi_i: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        envelope = torch.exp(-0.5 * self.omega * torch.sum(x.pow(2), dim=1, keepdim=True))
        return psi_r * envelope, psi_i * envelope

    def state_factors(self, x: torch.Tensor, n_states: int) -> torch.Tensor:
        x0 = x[:, 0] / max(self.x_max, 1e-6)
        y0 = x[:, 1] / max(self.x_max, 1e-6)
        columns = [torch.ones_like(x0)]
        if n_states >= 2:
            columns.append(x0)
        if n_states >= 3:
            columns.append(y0)
        for idx in range(3, n_states):
            columns.append((x0 + y0).pow(idx - 1))
        return torch.stack(columns[:n_states], dim=1)

    def anchor_spec(self, device: torch.device, n_states: int) -> tuple[torch.Tensor, torch.Tensor]:
        points = torch.tensor(
            [
                [0.0, 0.0],
                [1.2, 0.0],
                [0.0, 1.2],
            ],
            device=device,
            dtype=torch.float32,
        )
        if n_states > 3:
            extra = torch.zeros((n_states - 3, 2), device=device, dtype=torch.float32)
            points = torch.cat([points, extra], dim=0)
        targets = torch.full((n_states,), 0.30, device=device, dtype=torch.float32)
        return points[:n_states], targets[:n_states]

    def exact_energies(self, n_states: int, device: torch.device) -> torch.Tensor:
        levels = [self.omega * (nx + ny + 1) for nx, ny in self.basis[:n_states]]
        return torch.tensor(levels, device=device, dtype=torch.float32)

    def exact_wavefunctions(self, x: torch.Tensor, n_states: int) -> torch.Tensor:
        x0, y0 = x[:, 0], x[:, 1]
        states = []
        for nx, ny in self.basis[:n_states]:
            psi = _ho_1d_wavefunction(nx, x0, self.omega) * _ho_1d_wavefunction(ny, y0, self.omega)
            states.append(psi)
        real_part = torch.stack(states, dim=1)
        return torch.complex(real_part, torch.zeros_like(real_part))

    def line_slice(self, n_points: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, str]:
        axis = torch.linspace(-self.x_max, self.x_max, n_points, device=device)
        line = torch.stack([axis, torch.zeros_like(axis)], dim=1)
        return line, axis, "x (at y=0)"


class AnharmonicOscillator1D(QuantumSystem):
    def __init__(self, x_max: float = 5.0, lambda_4: float = 0.1, fd_grid_points: int = 900):
        super().__init__(
            key="anharmonic_1d",
            name="Anharmonic Oscillator",
            dim=1,
            low=[-x_max],
            high=[x_max],
            volume=2.0 * x_max,
        )
        self.x_max = x_max
        self.lambda_4 = lambda_4
        self.fd_grid_points = int(fd_grid_points)
        self._ref_grid: torch.Tensor | None = None
        self._ref_energies: torch.Tensor | None = None
        self._ref_wave: torch.Tensor | None = None

    def sample_boundary(self, n: int, device: torch.device) -> torch.Tensor:
        half = n // 2
        left = torch.full((half, 1), -self.x_max, device=device)
        right = torch.full((n - half, 1), self.x_max, device=device)
        return torch.cat([left, right], dim=0)

    def potential(self, x: torch.Tensor) -> torch.Tensor:
        x0 = x[:, 0]
        return 0.5 * x0.pow(2) + self.lambda_4 * x0.pow(4)

    def enforce_envelope(self, x: torch.Tensor, psi_r: torch.Tensor, psi_i: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        envelope = torch.exp(-0.2 * x[:, 0:1].pow(2))
        return psi_r * envelope, psi_i * envelope

    def state_factors(self, x: torch.Tensor, n_states: int) -> torch.Tensor:
        x0 = x[:, 0] / max(self.x_max, 1e-6)
        columns = [torch.ones_like(x0)]
        if n_states >= 2:
            columns.append(x0)
        if n_states >= 3:
            columns.append(x0.pow(2) - 0.3)
        for idx in range(3, n_states):
            columns.append(x0.pow(idx))
        return torch.stack(columns[:n_states], dim=1)

    def anchor_spec(self, device: torch.device, n_states: int) -> tuple[torch.Tensor, torch.Tensor]:
        points = torch.tensor([[0.0], [1.3], [2.3]], device=device, dtype=torch.float32)
        if n_states > 3:
            extra = torch.linspace(-2.5, 2.5, n_states - 3, device=device).unsqueeze(1)
            points = torch.cat([points, extra], dim=0)
        targets = torch.full((n_states,), 0.28, device=device, dtype=torch.float32)
        return points[:n_states], targets[:n_states]

    def _ensure_reference(self, n_states: int) -> None:
        if self._ref_energies is not None and self._ref_energies.numel() >= n_states:
            return

        n_grid = max(self.fd_grid_points, 400)
        x = torch.linspace(-self.x_max, self.x_max, n_grid, dtype=torch.float64)
        x_inner = x[1:-1]
        dx = x[1] - x[0]
        v = 0.5 * x_inner.pow(2) + self.lambda_4 * x_inner.pow(4)

        diag = (1.0 / dx.pow(2)) + v
        off_diag = torch.full((x_inner.numel() - 1,), -0.5 / dx.pow(2), dtype=torch.float64)
        hamiltonian = torch.diag(diag) + torch.diag(off_diag, diagonal=1) + torch.diag(off_diag, diagonal=-1)

        eigvals, eigvecs = torch.linalg.eigh(hamiltonian)
        eigvals = eigvals[:n_states]
        eigvecs = eigvecs[:, :n_states]

        norms = torch.sqrt(torch.sum(eigvecs.pow(2), dim=0) * dx)
        eigvecs = eigvecs / norms

        wave_full = torch.zeros((n_grid, n_states), dtype=torch.float64)
        wave_full[1:-1, :] = eigvecs
        for idx in range(n_states):
            peak = torch.argmax(torch.abs(wave_full[:, idx]))
            if wave_full[peak, idx].item() < 0.0:
                wave_full[:, idx] *= -1.0

        self._ref_grid = x
        self._ref_energies = eigvals
        self._ref_wave = wave_full

    @staticmethod
    def _interp_columns(x_eval: torch.Tensor, x_grid: torch.Tensor, y_grid: torch.Tensor) -> torch.Tensor:
        idx = torch.searchsorted(x_grid, x_eval)
        idx = torch.clamp(idx, min=1, max=x_grid.numel() - 1)
        x0 = x_grid[idx - 1]
        x1 = x_grid[idx]
        y0 = y_grid[idx - 1]
        y1 = y_grid[idx]
        w = ((x_eval - x0) / (x1 - x0)).unsqueeze(1)
        return y0 + w * (y1 - y0)

    def exact_energies(self, n_states: int, device: torch.device) -> torch.Tensor:
        self._ensure_reference(n_states)
        assert self._ref_energies is not None
        return self._ref_energies[:n_states].to(device=device, dtype=torch.float32)

    def exact_wavefunctions(self, x: torch.Tensor, n_states: int) -> torch.Tensor:
        self._ensure_reference(n_states)
        assert self._ref_grid is not None
        assert self._ref_wave is not None

        x_eval = x[:, 0].detach().cpu().to(torch.float64)
        x_eval = torch.clamp(x_eval, min=-self.x_max, max=self.x_max)
        wave_eval = self._interp_columns(
            x_eval,
            self._ref_grid,
            self._ref_wave[:, :n_states],
        )
        wave_eval = wave_eval.to(device=x.device, dtype=x.dtype)
        return torch.complex(wave_eval, torch.zeros_like(wave_eval))

    def line_slice(self, n_points: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, str]:
        axis = torch.linspace(-self.x_max, self.x_max, n_points, device=device)
        return axis[:, None], axis, "x"


class ParticleInABox3D(QuantumSystem):
    def __init__(self, box_length: float = 1.0):
        super().__init__(
            key="box_3d",
            name="3D Particle in a Box",
            dim=3,
            low=[0.0, 0.0, 0.0],
            high=[box_length, box_length, box_length],
            volume=box_length**3,
        )
        self.box_length = box_length
        self.basis = [(1, 1, 1), (1, 1, 2), (1, 2, 1), (2, 1, 1), (2, 2, 1), (2, 1, 2)]

    def potential(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros((x.shape[0],), device=x.device, dtype=x.dtype)

    def enforce_envelope(self, x: torch.Tensor, psi_r: torch.Tensor, psi_i: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        l = self.box_length
        envelope = (
            (x[:, 0:1] * (l - x[:, 0:1]))
            * (x[:, 1:2] * (l - x[:, 1:2]))
            * (x[:, 2:3] * (l - x[:, 2:3]))
        )
        envelope = 64.0 * envelope / (l**6)
        return psi_r * envelope, psi_i * envelope

    def state_factors(self, x: torch.Tensor, n_states: int) -> torch.Tensor:
        xc = (x[:, 0] / max(self.box_length, 1e-6)) - 0.5
        yc = (x[:, 1] / max(self.box_length, 1e-6)) - 0.5
        zc = (x[:, 2] / max(self.box_length, 1e-6)) - 0.5
        columns = [torch.ones_like(xc)]
        if n_states >= 2:
            columns.append(xc)
        if n_states >= 3:
            columns.append(yc)
        for idx in range(3, n_states):
            columns.append((xc + yc + zc).pow(idx - 1))
        return torch.stack(columns[:n_states], dim=1)

    def anchor_spec(self, device: torch.device, n_states: int) -> tuple[torch.Tensor, torch.Tensor]:
        l = self.box_length
        points = torch.tensor(
            [
                [0.30 * l, 0.35 * l, 0.40 * l],
                [0.72 * l, 0.33 * l, 0.41 * l],
                [0.33 * l, 0.72 * l, 0.41 * l],
            ],
            device=device,
            dtype=torch.float32,
        )
        if n_states > 3:
            extra = torch.full((n_states - 3, 3), 0.5 * l, device=device, dtype=torch.float32)
            points = torch.cat([points, extra], dim=0)
        targets = torch.full((n_states,), 0.26, device=device, dtype=torch.float32)
        return points[:n_states], targets[:n_states]

    def exact_energies(self, n_states: int, device: torch.device) -> torch.Tensor:
        l = self.box_length
        energies = [(math.pi**2) * (nx * nx + ny * ny + nz * nz) / (2.0 * l * l) for nx, ny, nz in self.basis[:n_states]]
        return torch.tensor(energies, device=device, dtype=torch.float32)

    def exact_wavefunctions(self, x: torch.Tensor, n_states: int) -> torch.Tensor:
        l = self.box_length
        norm = (2.0 / l) ** 1.5
        states = []
        for nx, ny, nz in self.basis[:n_states]:
            psi = (
                norm
                * torch.sin(nx * math.pi * x[:, 0] / l)
                * torch.sin(ny * math.pi * x[:, 1] / l)
                * torch.sin(nz * math.pi * x[:, 2] / l)
            )
            states.append(psi)
        real_part = torch.stack(states, dim=1)
        return torch.complex(real_part, torch.zeros_like(real_part))

    def line_slice(self, n_points: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, str]:
        axis = torch.linspace(0.0, self.box_length, n_points, device=device)
        y = torch.full_like(axis, 0.37 * self.box_length)
        z = torch.full_like(axis, 0.61 * self.box_length)
        line = torch.stack([axis, y, z], dim=1)
        return line, axis, "x (at y=0.37L, z=0.61L)"


class HydrogenAtomRadial(QuantumSystem):
    def __init__(self, r_min: float = 1e-3, r_max: float = 30.0):
        super().__init__(
            key="hydrogen",
            name="Hydrogen Atom (Radial s-states)",
            dim=1,
            low=[r_min],
            high=[r_max],
            volume=r_max - r_min,
        )
        self.r_min = r_min
        self.r_max = r_max

    def sample_boundary(self, n: int, device: torch.device) -> torch.Tensor:
        half = n // 2
        left = torch.full((half, 1), self.r_min, device=device)
        right = torch.full((n - half, 1), self.r_max, device=device)
        return torch.cat([left, right], dim=0)

    def potential(self, x: torch.Tensor) -> torch.Tensor:
        r = torch.clamp(x[:, 0], min=self.r_min)
        return -1.0 / r

    def enforce_envelope(self, x: torch.Tensor, psi_r: torch.Tensor, psi_i: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        r = x[:, 0:1]
        envelope = r * (self.r_max - r) * torch.exp(-r / self.r_max)
        envelope = envelope / max(self.r_max, 1.0)
        return psi_r * envelope, psi_i * envelope

    def state_factors(self, x: torch.Tensor, n_states: int) -> torch.Tensor:
        r = x[:, 0]
        columns = [torch.ones_like(r)]
        if n_states >= 2:
            columns.append((r - 2.0) / 10.0)
        if n_states >= 3:
            columns.append(((r - 1.6) * (r - 6.0)) / 220.0)
        for idx in range(3, n_states):
            columns.append((r / max(self.r_max, 1e-6)).pow(idx))
        return torch.stack(columns[:n_states], dim=1)

    def anchor_spec(self, device: torch.device, n_states: int) -> tuple[torch.Tensor, torch.Tensor]:
        points = torch.tensor([[0.8], [3.8], [8.8]], device=device, dtype=torch.float32)
        if n_states > 3:
            extra = torch.linspace(10.0, 0.8 * self.r_max, n_states - 3, device=device).unsqueeze(1)
            points = torch.cat([points, extra], dim=0)
        targets = torch.full((n_states,), 0.24, device=device, dtype=torch.float32)
        return points[:n_states], targets[:n_states]

    def exact_energies(self, n_states: int, device: torch.device) -> torch.Tensor:
        energies = [-(0.5 / (n * n)) for n in range(1, n_states + 1)]
        return torch.tensor(energies, device=device, dtype=torch.float32)

    def exact_wavefunctions(self, x: torch.Tensor, n_states: int) -> torch.Tensor:
        r = torch.clamp(x[:, 0], min=self.r_min)
        states = []
        for n in range(1, n_states + 1):
            rho = 2.0 * r / n
            laguerre = _generalized_laguerre(n - 1, 1.0, rho)
            radial_r = (2.0 / (n**1.5)) * torch.exp(-r / n) * laguerre
            u = r * radial_r
            states.append(u)
        real_part = torch.stack(states, dim=1)
        return torch.complex(real_part, torch.zeros_like(real_part))

    def line_slice(self, n_points: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, str]:
        axis = torch.linspace(self.r_min, self.r_max, n_points, device=device)
        return axis[:, None], axis, "r"


def build_system(system_key: str) -> QuantumSystem:
    key = system_key.lower().strip()
    if key == "ho_1d":
        return HarmonicOscillator1D()
    if key == "ho_2d":
        return HarmonicOscillator2D()
    if key == "anharmonic_1d":
        return AnharmonicOscillator1D()
    if key == "box_3d":
        return ParticleInABox3D()
    if key == "hydrogen":
        return HydrogenAtomRadial()
    valid = ", ".join(["ho_1d", "ho_2d", "anharmonic_1d", "box_3d", "hydrogen"])
    raise ValueError(f"Unknown system key '{system_key}'. Valid keys: {valid}")
