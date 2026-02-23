"""hrp_tree_sp500.py

Build an HRP (Hierarchical Risk Parity) clustering tree from weekly S&P 500 data.

Assumptions about your file (wk_price_SP500.txt):
- Rows are time (weekly observations)
- Columns are assets (S&P 500 constituents)
- No header (or messy whitespace-separated text)

Outputs:
- Linkage matrix Z (SciPy)
- HRP leaf order (quasi-diagonalized order) as column indices and names
- Optional dendrogram plot

Install deps:
    pip install numpy pandas scipy matplotlib
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, leaves_list, linkage, to_tree
from scipy.spatial.distance import squareform


@dataclass(frozen=True)
class HRPTreeResult:
    linkage: np.ndarray
    dist: pd.DataFrame
    corr: pd.DataFrame
    returns: pd.DataFrame
    leaf_order: List[int]
    leaf_names: List[str]


def _load_prices(path: str) -> pd.DataFrame:
    """Load a weekly price *matrix*.

    Supported inputs:
    - Whitespace-separated .txt with no header (rows=time, cols=assets)
    - CSV with header row (cols=assets; optional date column/index)

    Returns:
        DataFrame (T x N) with numeric prices and string column names.

    Raises:
        FileNotFoundError if path doesn't exist
        ValueError if fewer than 2 asset columns are present
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")

    ext = os.path.splitext(path)[1].lower()

    # 1) Try CSV with headers (common case)
    if ext in {".csv", ".tsv"}:
        df = pd.read_csv(path)
        # If a date column exists, try setting it as index (optional)
        for dc in ("date", "Date", "DATE", "time", "Time", "TIME"):
            if dc in df.columns:
                df[dc] = pd.to_datetime(df[dc], errors="coerce")
                df = df.set_index(dc)
                break
        prices = df.apply(pd.to_numeric, errors="coerce")
        prices = prices.dropna(axis=1, how="all").dropna(axis=0, how="all")
    else:
        # 2) Try flexible whitespace parsing
        try:
            raw = pd.read_csv(path, sep=None, engine="python", header=None)
            raw = raw.dropna(axis=1, how="all")
            prices = raw.apply(pd.to_numeric, errors="coerce")
            prices = prices.dropna(axis=0, how="all")
        except Exception:
            # 3) Fallback: numpy loadtxt
            arr = np.loadtxt(path)
            if arr.ndim == 1:
                # single series (index level) -> not enough for HRP tree
                arr = arr.reshape(-1, 1)
            prices = pd.DataFrame(arr)

    # Keep only columns with full data (simplest robust correlation)
    prices = prices.dropna(axis=1, how="any")

    if prices.shape[1] < 2:
        raise ValueError(
            "HRP tree requires a multi-asset price matrix (2+ asset columns). "
            f"Parsed shape was {prices.shape}. If you only have the S&P 500 index level "
            "(one column), you can’t form an HRP tree—use constituent prices instead."
        )

    prices.columns = [str(c) for c in prices.columns]
    return prices


def _log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    prices_safe = prices.clip(lower=1e-12)
    rets = np.log(prices_safe / prices_safe.shift(1))
    rets = rets.replace([np.inf, -np.inf], np.nan).dropna(axis=0, how="any")

    if len(rets) < 3:
        raise ValueError(f"Not enough return rows after cleaning: {rets.shape}")

    return rets


def hrp_tree_from_returns(
    returns: pd.DataFrame,
    linkage_method: str = "single",
) -> HRPTreeResult:
    """Compute HRP tree inputs from a returns matrix (T x N).

    HRP clustering commonly uses:
    - distance d(i,j) = sqrt(0.5*(1 - corr(i,j)))
    - linkage = 'single'

    Args:
        returns: DataFrame with columns as assets
        linkage_method: SciPy linkage method (default 'single')

    Returns:
        HRPTreeResult with linkage and leaf order.
    """
    corr = returns.corr()
    dist = np.sqrt(0.5 * (1.0 - corr)).clip(lower=0.0)

    # condensed distance for scipy
    dist_condensed = squareform(dist.values, checks=False)

    Z = linkage(dist_condensed, method=linkage_method)
    order = leaves_list(Z).tolist()
    names = [returns.columns[i] for i in order]

    return HRPTreeResult(
        linkage=Z,
        dist=dist,
        corr=corr,
        returns=returns,
        leaf_order=order,
        leaf_names=names,
    )


def plot_poincare_disk(res: HRPTreeResult, show_labels: bool = False) -> None:
    """Plot the HRP tree on the Poincaré disk.

    - Radius encodes cluster height (hyperbolic radial coordinate)
    - Angle encodes position along the HRP leaf order
    """
    import matplotlib.pyplot as plt

    Z = res.linkage
    n_leaves = res.returns.shape[1]

    # Build scipy cluster tree
    root, node_list = to_tree(Z, rd=True)

    # 1) Assign angles to leaves according to HRP order
    leaf_angles = {}
    for idx_in_order, leaf_id in enumerate(res.leaf_order):
        theta = 2.0 * np.pi * idx_in_order / n_leaves
        leaf_angles[leaf_id] = theta

    # 2) Compute max height for radius scaling
    max_height = max(node.dist for node in node_list) or 1.0

    def hyperbolic_radius(h: float) -> float:
        # Map dendrogram height in [0, max_height] to hyperbolic radius in (0, 1)
        t = max(h, 0.0) / max_height
        return float(np.tanh(0.5 * 3.0 * t))  # 3.0 controls crowding near boundary

    # 3) Recursively assign positions
    coords: dict[int, Tuple[float, float]] = {}

    def assign_pos(node) -> Tuple[float, float, float]:
        """Return (radius, angle, height) for this node."""
        if node.is_leaf():
            leaf_id = node.id
            theta = leaf_angles[leaf_id]
            r = hyperbolic_radius(node.dist)
        else:
            r_child_l, theta_l, _ = assign_pos(node.left)
            r_child_r, theta_r, _ = assign_pos(node.right)
            # Place internal node at mean angle of children
            # (unwrap simple crossing at 2π if needed)
            if abs(theta_r - theta_l) > np.pi:
                # wrap one angle
                if theta_l > theta_r:
                    theta_l -= 2 * np.pi
                else:
                    theta_r -= 2 * np.pi
            theta = 0.5 * (theta_l + theta_r)
            # use its own height for radius
            r = hyperbolic_radius(node.dist)
        x, y = r * np.cos(theta), r * np.sin(theta)
        coords[node.id] = (x, y)
        return r, theta, node.dist

    assign_pos(root)

    # 4) Collect edges (parent-child)
    edges = []
    for node in node_list:
        if node.left is not None:
            edges.append((node.id, node.left.id))
        if node.right is not None:
            edges.append((node.id, node.right.id))

    # 5) Plot
    fig, ax = plt.subplots(figsize=(8, 8))

    # Unit circle boundary of Poincaré disk
    circle = plt.Circle((0, 0), 1.0, color="black", fill=False, linewidth=1.0, alpha=0.5)
    ax.add_artist(circle)

    def plot_geodesic(p: Tuple[float, float], q: Tuple[float, float], n: int = 40) -> None:
        """Plot Poincaré geodesic between p and q (both inside unit disk)."""
        px, py = float(p[0]), float(p[1])
        qx, qy = float(q[0]), float(q[1])

        # If points are (nearly) collinear with origin, geodesic is a diameter (straight line)
        det = px * qy - py * qx
        if abs(det) < 1e-10:
            ax.plot([px, qx], [py, qy], color="0.5", linewidth=0.5)
            return

        # Solve for Euclidean circle center c such that the circle is orthogonal to unit circle.
        # For orthogonal circle: |c|^2 = r^2 + 1, and for each endpoint z: c·z = (|z|^2 + 1)/2
        A = np.array([[px, py], [qx, qy]], dtype=float)
        b = np.array([(px * px + py * py + 1.0) / 2.0, (qx * qx + qy * qy + 1.0) / 2.0], dtype=float)
        cx, cy = np.linalg.solve(A, b)

        c_norm2 = cx * cx + cy * cy
        r2 = c_norm2 - 1.0
        if r2 <= 0:
            # Numerical fallback
            ax.plot([px, qx], [py, qy], color="0.5", linewidth=0.5)
            return

        r = float(np.sqrt(r2))

        a0 = float(np.arctan2(py - cy, px - cx))
        a1 = float(np.arctan2(qy - cy, qx - cx))

        # choose the shorter angular direction
        da = (a1 - a0 + np.pi) % (2 * np.pi) - np.pi
        angles = a0 + np.linspace(0.0, da, n)

        xs = cx + r * np.cos(angles)
        ys = cy + r * np.sin(angles)

        ax.plot(xs, ys, color="0.5", linewidth=0.5)

    # Edges (true Poincaré geodesics)
    for parent, child in edges:
        plot_geodesic(coords[parent], coords[child])

    # Leaves
    leaf_x = []
    leaf_y = []
    for leaf_id in res.leaf_order:
        x, y = coords[leaf_id]
        leaf_x.append(x)
        leaf_y.append(y)
    ax.scatter(leaf_x, leaf_y, s=8, color="tab:blue", zorder=3)

    if show_labels and len(res.leaf_names) == len(res.leaf_order):
        for leaf_id, name in zip(res.leaf_order, res.leaf_names):
            x, y = coords[leaf_id]
            ax.text(x, y, str(name), fontsize=5, ha="center", va="center")

    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-1.05, 1.05)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    ax.set_title("HRP dendrogram on Poincaré disk")

    plt.tight_layout()
    plt.show()


def main(
    file_path: Optional[str] = None,
    plot: bool = False,
    max_labels: int = 60,
    poincare: bool = False,
) -> None:
    if file_path is None:
        file_path = os.path.expanduser(r"~\Downloads\wk_price_SP500.txt")

    print(f"Reading: {file_path}")

    prices = _load_prices(file_path)
    returns = _log_returns(prices)

    res = hrp_tree_from_returns(returns, linkage_method="single")

    print(f"Loaded prices: {prices.shape[0]} rows x {prices.shape[1]} assets")
    print(f"Returns:       {returns.shape[0]} rows x {returns.shape[1]} assets")
    print(f"Linkage Z:     {res.linkage.shape}")
    print("\nHRP leaf order (first 25):")
    print(res.leaf_order[:25])
    print("\nHRP leaf names (first 25):")
    print(res.leaf_names[:25])

    if plot:
        import matplotlib.pyplot as plt

        plt.figure(figsize=(14, 6))
        show_labels = returns.shape[1] <= max_labels
        dendrogram(
            res.linkage,
            labels=list(returns.columns) if show_labels else None,
            leaf_rotation=90,
            leaf_font_size=7 if show_labels else 6,
            no_labels=not show_labels,
        )
        plt.title("HRP clustering tree (correlation distance, single linkage)")
        plt.tight_layout()
        plt.show()

    if poincare:
        plot_poincare_disk(res, show_labels=False)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Build an HRP clustering tree from weekly prices")
    p.add_argument(
        "--file",
        default=None,
        help=r"Path to price matrix (e.g. C:\Users\Admin\Downloads\wk_prices.csv)",
    )
    p.add_argument("--plot", action="store_true", help="Show dendrogram plot")
    p.add_argument("--max-labels", type=int, default=60, help="Max labels to render")
    p.add_argument("--poincare", action="store_true", help="Plot HRP tree on Poincaré disk")
    args = p.parse_args()

    main(
        file_path=args.file,
        plot=args.plot,
        max_labels=args.max_labels,
        poincare=args.poincare,
    )
