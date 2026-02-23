from __future__ import annotations

import importlib.util
import uuid
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, List

import numpy as np
import torch


@dataclass
class TTNArtifacts:
    J: torch.Tensor
    h: torch.Tensor
    marginals: Dict[int, torch.Tensor]
    free_energy: float
    log_partition: float
    temperature: float
    beta: float
    market: str
    tickers: List[str]
    mean_returns: np.ndarray
    covariance: np.ndarray
    correlation: np.ndarray
    J_tree: np.ndarray
    net: Any
    contractor: Any


class TTNIntegration:
    """Loads and executes the existing TTN implementation without code duplication."""

    def __init__(self, device: torch.device | None = None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def load_existing_ttn(
        self,
        folder_path: str | Path,
        market: str = "SP500",
        temperature: float = 1.0,
        n_max: int = 8,
        use_rmt_cleaning: bool = True,
        force_synthetic_data: bool = False,
    ) -> TTNArtifacts:
        folder = Path(folder_path).expanduser().resolve()
        script_path = folder / "ttn_global_markets.py"
        if not script_path.exists():
            raise FileNotFoundError(f"Cannot find TTN script at {script_path}")

        module = self._load_python_module(script_path)
        beta = 1.0 / float(temperature)

        train_df, _ = self._load_market_data(module, market=market, force_synthetic=force_synthetic_data)
        tickers = list(train_df.columns)

        train_returns = np.log(train_df / train_df.shift(1)).dropna()
        mean_returns = train_returns.mean().values * 252.0
        cov = train_returns.cov().values * 252.0
        corr = self._cov_to_corr(cov)

        if (
            use_rmt_cleaning
            and hasattr(module, "rmt_clean_correlation")
            and len(train_returns) > len(mean_returns)
        ):
            corr = module.rmt_clean_correlation(corr, len(train_returns))

        net = module.TensorNetworkXY(n_max=n_max, beta=beta)
        net.build_from_data(corr, mean_returns)
        net.initialize_tensors()

        contractor = module.TNContractor(net)
        log_z = float(contractor.contract())
        contractor.compute_environment()
        marginals_raw = contractor.get_marginals()

        marginals = {
            int(k): v.detach().to(dtype=torch.float64, device=self.device)
            for k, v in marginals_raw.items()
        }
        h = np.array([float(net.nodes[i].external_field) for i in range(net.n_leaves)], dtype=np.float64)

        J_tree = self._extract_tree_coupling_matrix(net)
        if np.allclose(J_tree, 0.0):
            # Fallback: direct coupling proxy from TTN input correlation.
            J_eff = corr.copy()
        else:
            J_eff = J_tree

        np.fill_diagonal(J_eff, 0.0)
        J_eff = 0.5 * (J_eff + J_eff.T)
        free_energy = -log_z / beta

        return TTNArtifacts(
            J=torch.as_tensor(J_eff, dtype=torch.float64, device=self.device),
            h=torch.as_tensor(h, dtype=torch.float64, device=self.device),
            marginals=marginals,
            free_energy=float(free_energy),
            log_partition=log_z,
            temperature=float(temperature),
            beta=beta,
            market=market,
            tickers=tickers,
            mean_returns=mean_returns,
            covariance=cov,
            correlation=corr,
            J_tree=J_tree,
            net=net,
            contractor=contractor,
        )

    @staticmethod
    def _load_python_module(script_path: Path) -> ModuleType:
        module_name = f"ttn_global_markets_{uuid.uuid4().hex}"
        spec = importlib.util.spec_from_file_location(module_name, str(script_path))
        if spec is None or spec.loader is None:
            raise ImportError(f"Unable to load module from {script_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    @staticmethod
    def _load_market_data(module: ModuleType, market: str, force_synthetic: bool):
        if force_synthetic and hasattr(module, "generate_synthetic_data"):
            return module.generate_synthetic_data(market)
        return module.download_market_data(market)

    @staticmethod
    def _cov_to_corr(cov: np.ndarray) -> np.ndarray:
        std = np.sqrt(np.clip(np.diag(cov), 1e-12, None))
        corr = cov / np.outer(std, std)
        corr = 0.5 * (corr + corr.T)
        corr = np.clip(corr, -1.0, 1.0)
        np.fill_diagonal(corr, 1.0)
        return corr

    @staticmethod
    def _path_to_root(net: Any, leaf_id: int) -> List[int]:
        path = [leaf_id]
        current = leaf_id
        while net.nodes[current].parent_id is not None:
            current = net.nodes[current].parent_id
            path.append(current)
        return path

    def _extract_tree_coupling_matrix(self, net: Any) -> np.ndarray:
        n = net.n_leaves
        if n <= 1:
            return np.zeros((n, n), dtype=np.float64)

        paths = [self._path_to_root(net, i) for i in range(n)]
        index_maps = [{node_id: idx for idx, node_id in enumerate(path)} for path in paths]

        J = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            for j in range(i + 1, n):
                lca = None
                for node_id in paths[i]:
                    if node_id in index_maps[j]:
                        lca = node_id
                        break
                if lca is None:
                    coupling = 0.0
                else:
                    weights: List[float] = []
                    current = i
                    while current != lca:
                        w = float(net.nodes[current].coupling_to_parent)
                        weights.append(max(w, 1e-6))
                        current = net.nodes[current].parent_id
                    current = j
                    while current != lca:
                        w = float(net.nodes[current].coupling_to_parent)
                        weights.append(max(w, 1e-6))
                        current = net.nodes[current].parent_id
                    if not weights:
                        coupling = 0.0
                    else:
                        coupling = float(np.prod(weights))

                J[i, j] = coupling
                J[j, i] = coupling

        return J


class TTNIntegrationFacade:
    """Simple facade requested by spec."""

    def __init__(self, device: torch.device | None = None):
        self.integration = TTNIntegration(device=device)

    def load_existing_ttn(self, folder_path: str | Path, **kwargs) -> TTNArtifacts:
        return self.integration.load_existing_ttn(folder_path=folder_path, **kwargs)
