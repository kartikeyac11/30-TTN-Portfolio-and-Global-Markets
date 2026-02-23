# ============================================
# Robust HRP Tree from messy .txt S&P500 data
# ============================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.spatial.distance import squareform

# --------------------------------------------
# 1. File path
# --------------------------------------------
FILE_PATH = r"C:\Users\Admin\Downloads\wk_price_SP500.txt"

# --------------------------------------------
# 2. Load raw txt (NO header assumption)
# --------------------------------------------
raw = pd.read_csv(
    FILE_PATH,
    sep=None,
    engine="python",
    header=None
)

print("Raw shape:", raw.shape)

# --------------------------------------------
# 3. Drop completely empty columns
# --------------------------------------------
raw = raw.dropna(axis=1, how="all")

print("After dropping empty columns:", raw.shape)

# --------------------------------------------
# 4. Convert everything to numeric
# --------------------------------------------
prices = raw.apply(pd.to_numeric, errors="coerce")

# --------------------------------------------
# 5. Drop assets with missing data
# --------------------------------------------
prices = prices.dropna(axis=1, how="any")

print("Final clean price matrix:", prices.shape)

# --------------------------------------------
# 6. Compute log-returns
# --------------------------------------------
returns = np.log(prices / prices.shift(1)).dropna()

# --------------------------------------------
# 7. Correlation matrix
# --------------------------------------------
corr = returns.corr()

print("Correlation matrix shape:", corr.shape)

# --------------------------------------------
# 8. Correlation → distance
# --------------------------------------------
dist = np.sqrt(0.5 * (1 - corr))

# Condensed distance matrix
dist_condensed = squareform(dist.values)

# --------------------------------------------
# 9. Hierarchical clustering
# --------------------------------------------
Z = linkage(dist_condensed, method="ward")

# --------------------------------------------
# 10. Plot dendrogram
# --------------------------------------------
plt.figure(figsize=(14, 6))
dendrogram(
    Z,
    leaf_rotation=90,
    leaf_font_size=6,
    no_labels=True   # too many assets
)

plt.title("Hierarchical Tree of S&P 500 (Weekly Data)")
plt.tight_layout()
plt.show()
