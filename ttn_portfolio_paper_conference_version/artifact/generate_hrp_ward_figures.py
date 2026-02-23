"""Generate HRP Ward-clustering correlation comparison figures for all markets."""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform

from ttn_global_markets import (
    MARKET_NAMES,
    download_market_data,
)


MARKET_ORDER = [
    "SP500",
    "FTSE100",
    "DAX40",
    "NIKKEI225",
    "HANGSENG",
    "NIFTY50",
    "CAC40",
    "ASX50",
]


def ward_reorder(corr: np.ndarray) -> np.ndarray:
    """Return leaf order from Ward linkage on correlation distance."""
    dist = np.sqrt(np.clip((1.0 - corr) / 2.0, 0.0, 1.0))
    dist = (dist + dist.T) / 2.0
    np.fill_diagonal(dist, 0.0)
    z = linkage(squareform(dist), method="ward")
    return leaves_list(z)


def main() -> None:
    for market in MARKET_ORDER:
        print(f"\nGenerating HRP Ward figure for {market} ...")
        train_data, _ = download_market_data(market)

        train_returns = np.log(train_data / train_data.shift(1)).dropna()
        cov = train_returns.cov().values
        std = np.sqrt(np.diag(cov))
        corr = cov / np.outer(std, std)
        corr = np.clip(corr, -1, 1)
        np.fill_diagonal(corr, 1.0)

        order = ward_reorder(corr)
        corr_hrp = corr[np.ix_(order, order)]

        fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.8))

        im1 = axes[0].imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
        axes[0].set_title("Before HRP (Raw Correlation)", fontsize=10)
        axes[0].set_xlabel("Asset")
        axes[0].set_ylabel("Asset")

        im2 = axes[1].imshow(corr_hrp, cmap="RdBu_r", vmin=-1, vmax=1)
        axes[1].set_title("After HRP Ward Clustering", fontsize=10)
        axes[1].set_xlabel("Asset (Ward Order)")
        axes[1].set_ylabel("Asset (Ward Order)")

        fig.suptitle(
            f"{MARKET_NAMES[market]}: Correlation Matrix Before/After HRP Ward Clustering",
            fontsize=11,
            fontweight="bold",
        )
        fig.subplots_adjust(left=0.06, right=0.90, top=0.80, bottom=0.12, wspace=0.16)
        cax = fig.add_axes([0.915, 0.14, 0.018, 0.64])
        cbar = fig.colorbar(im2, cax=cax)
        cbar.set_label("Correlation")

        out = f"HRP_{market}_corr_comparison.png"
        fig.savefig(out, dpi=180, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved {out}")


if __name__ == "__main__":
    main()
