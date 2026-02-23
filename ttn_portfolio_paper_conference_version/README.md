# Tensor Network Portfolio Optimization: A Statistical Mechanics Approach to Global Asset Allocation

Artifact package for the paper submitted to the Quantum Software Workshop (QSW).

This repository contains all source code, pre-generated figures, and numerical results
needed to reproduce every table and figure in the paper.

---

## Contents

```
.
├── ttn_global_markets.py          # Main pipeline: data, model, optimization, figures
├── generate_hrp_ward_figures.py   # HRP Ward clustering diagnostic figures (Fig. 7)
├── requirements.txt               # Python dependencies
├── references.bib                 # BibTeX bibliography
├── conference_main.tex            # LaTeX paper source
├── conference_main.pdf            # Compiled paper
├── MIXED_GLOBAL_weights.csv       # Portfolio weights for the 40-asset global portfolio
├── SP500_ttn_results.png          # Fig. 1a: S&P 500 six-panel dashboard
├── FTSE100_ttn_results.png        # Fig. 1b: FTSE 100 six-panel dashboard
├── DAX40_ttn_results.png          # Fig. 2a: DAX 40 six-panel dashboard
├── NIKKEI225_ttn_results.png      # Fig. 2b: Nikkei 225 six-panel dashboard
├── HANGSENG_ttn_results.png       # Fig. 3a: Hang Seng six-panel dashboard
├── NIFTY50_ttn_results.png        # Fig. 3b: Nifty 50 six-panel dashboard
├── CAC40_ttn_results.png          # Fig. 4a: CAC 40 six-panel dashboard
├── ASX50_ttn_results.png          # Fig. 4b: ASX 50 six-panel dashboard
├── MIXED_GLOBAL_ttn_results.png   # Fig. 5: Mixed global portfolio dashboard
├── poincare_embedding_demo.png    # Fig. 6: Poincare disk embedding demonstration
├── HRP_SP500_corr_comparison.png  # Fig. 7a: HRP Ward diagnostic, S&P 500
├── HRP_FTSE100_corr_comparison.png
├── HRP_DAX40_corr_comparison.png
├── HRP_NIKKEI225_corr_comparison.png
├── HRP_HANGSENG_corr_comparison.png
├── HRP_NIFTY50_corr_comparison.png
├── HRP_CAC40_corr_comparison.png
└── HRP_ASX50_corr_comparison.png
```

---

## Requirements

- Python 3.9 or later
- Internet connection (for live market data download via `yfinance`)

### Install dependencies

```bash
pip install -r requirements.txt
```

For GPU acceleration (optional, not required):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu118
```

The code automatically detects and uses a CUDA GPU if available; it falls back to CPU otherwise.
All reported results were produced on CPU.

---

## Reproducing All Results

### Step 1 — Run the main optimization pipeline

```bash
python ttn_global_markets.py
```

This script:
1. Downloads daily adjusted closing prices for all 8 markets via `yfinance`
   (training window: Jan 2023 – Jan 2025; test window: Jan 2025 – Jan 2026).
2. Applies RMT (Marchenko-Pastur) cleaning to each correlation matrix.
3. Builds Ward-linkage hierarchical trees and Poincare disk embeddings.
4. Runs the TTN free-energy optimization over 15 temperatures in [0.1, 10.0].
5. Evaluates out-of-sample Sharpe ratios.
6. Generates all nine dashboard figures (8 single-market + 1 mixed global).
7. Saves `MIXED_GLOBAL_weights.csv` with portfolio weights for all temperatures.
8. Writes a plain-text `SUMMARY_REPORT.txt` with the numbers in Tables 1 and 2.

Output is written to `C:/Users/Admin/Downloads/ttn_global_markets/` by default.
To change the output path, edit the `save_dir` variable in `main()`.

Expected runtime: approximately 10–25 minutes on CPU (depending on hardware).
No GPU is required.

### Step 2 — Generate HRP Ward clustering figures

```bash
python generate_hrp_ward_figures.py
```

This regenerates the before/after HRP Ward correlation matrix comparisons (Fig. 7)
for all 8 markets. Figures are saved to the current working directory.

### Step 3 — Recompile the paper PDF

```bash
pdflatex conference_main.tex
bibtex conference_main
pdflatex conference_main.tex
pdflatex conference_main.tex
```

Requires a standard LaTeX distribution (TeX Live or MiKTeX) with the IEEEtran class.

---

## Hyperparameters

All hyperparameters match the values reported in Section III-C of the paper:

| Parameter | Value | Description |
|---|---|---|
| `ALPHA` | 0.5 | Coupling decay rate for hyperbolic distance |
| `LAMBDA` | 5.0 | Return-seeking field strength |
| `n_max` | 8 | Fourier mode truncation (bond dimension D = 17) |
| `TEMP_MIN` | 0.1 | Lower bound of temperature sweep |
| `TEMP_MAX` | 10.0 | Upper bound of temperature sweep |
| `TEMP_POINTS` | 15 | Number of equidistant temperature grid points |
| Train window | Jan 2023 – Jan 2025 | 504 trading days |
| Test window | Jan 2025 – Jan 2026 | 252 trading days |

---

## Data Note

Market price data is downloaded live from Yahoo Finance via `yfinance` at runtime.
Because Yahoo Finance data is updated continuously, exact numerical results may differ
slightly from those reported in the paper depending on the download date and any
retrospective adjustments applied by the data provider.

The pre-generated figures and `MIXED_GLOBAL_weights.csv` included in this package
correspond to a download performed during the paper's evaluation window (Jan 2025 –
Jan 2026) and reflect the exact numbers in Tables 1 and 2.

To reproduce figures exactly, use the provided PNG files directly rather than
re-running the scripts with a later download date.

---

## Lightweight Execution Path

To run only the mixed global portfolio (fastest path, ~2–3 minutes on CPU):

```python
from ttn_global_markets import analyze_mixed_global_portfolio
import os
save_dir = "output"
os.makedirs(save_dir, exist_ok=True)
analyze_mixed_global_portfolio(save_dir, n_per_country=5)
```

---

## Fallback: Synthetic Data

If `yfinance` downloads fail (network restrictions, API rate limits), the pipeline
automatically falls back to synthetic data generated with matching statistical
properties (sector correlation structure, realistic return/volatility parameters).
Results on synthetic data will differ numerically from the paper but will demonstrate
the same qualitative temperature-dependent behaviour.

---

## Market Tickers

| Market | Exchange | Ticker suffix | Example |
|---|---|---|---|
| S&P 500 | NYSE / NASDAQ | (none) | AAPL, MSFT |
| FTSE 100 | London | `.L` | SHEL.L, AZN.L |
| DAX 40 | Frankfurt | `.DE` | SAP.DE, SIE.DE |
| Nikkei 225 | Tokyo | `.T` | 7203.T, 6758.T |
| Hang Seng | Hong Kong | `.HK` | 0700.HK, 9988.HK |
| Nifty 50 | NSE India | `.NS` | RELIANCE.NS, TCS.NS |
| CAC 40 | Euronext Paris | `.PA` | MC.PA, OR.PA |
| ASX 50 | Australian | `.AX` | BHP.AX, CBA.AX |
