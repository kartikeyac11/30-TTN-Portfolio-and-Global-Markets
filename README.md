# 30 - TTN Portfolio and Global Markets

## Overview
**Global portfolio optimization using TTN quantum rotor methods** across 9 major international market indices. Also includes personal portfolio analysis. Generates comprehensive per-market results, animations, and summary reports.

## Files
| File | Description |
|------|-------------|
| `ttn_global_markets.py` | Main global markets optimizer (~51 KB) |
| `ttn_personal_portfolio.py` | Personal portfolio analysis (~71 KB) |
| `SUMMARY_REPORT.txt` | Summary of results across all markets |
| `*.pdf`, `*.tex` | Papers and LaTeX source |
| Per-market subdirectories | Results organized by market |

## Directory Structure
```
30 - TTN Portfolio and Global Markets/
├── SP500/          - S&P 500 (US)
├── DAX40/          - DAX 40 (Germany)
├── FTSE100/        - FTSE 100 (UK)
├── HANGSENG/       - Hang Seng (Hong Kong)
├── NIKKEI225/      - Nikkei 225 (Japan)
├── ASX50/          - ASX 50 (Australia)
├── CAC40/          - CAC 40 (France)
├── MIXED_GLOBAL/   - Combined global portfolio
└── (personal portfolio files)
```

## Markets Covered
| Market | Index | Region |
|--------|-------|--------|
| S&P 500 | SPX | USA |
| DAX 40 | DAX | Germany |
| FTSE 100 | UKX | UK |
| Hang Seng | HSI | Hong Kong |
| Nikkei 225 | N225 | Japan |
| ASX 50 | AS51 | Australia |
| CAC 40 | CAC | France |
| Nifty 50 | NIFTY | India |
| Global Mix | — | Cross-market |

## Method
- Downloads index constituent data via `yfinance`
- Computes log returns, correlation matrices, and Poincaré embeddings
- Builds TTN topology from Ward linkage dendrogram
- Runs quantum rotor free energy optimization at multiple temperatures
- Benchmarks against Markowitz and HRP

## Outputs Per Market
| Output | Description |
|--------|-------------|
| `*_portfolio_weights.png` | TTN vs. benchmark allocations |
| `*_poincare.png` | Hyperbolic asset embedding |
| `*_efficient_frontier.png` | Risk-return comparison |
| `*_risk_flow.png` | Risk flow visualization |
| `poincare_embedding_animation.gif` | Animated embedding (16+ frames) |

## Personal Portfolio
`ttn_personal_portfolio.py` applies the TTN framework to a custom list of holdings, including:
- Correlation-based asset grouping
- Temperature-sweep allocation
- Risk decomposition

## Dependencies
- `numpy`, `scipy`, `pandas`
- `torch` (with CUDA)
- `matplotlib`
- `yfinance`

## Usage
```bash
python ttn_global_markets.py
python ttn_personal_portfolio.py
```
