# Indian IPO GMP Predictor & Heatmap Dashboard

Predicts unofficial Grey Market Premium (**GMP %** and **₹**) and estimated opening listing gains for active Indian Mainboard & SME IPOs using machine learning trained on real historical Indian IPO data (`2020–2026`), paired with a **TradingView-style squarified heatmap dashboard**.

## Files

| File | Description |
| --- | --- |
| `live_ipo_gmp_predictor.py` | Downloads real historical IPO data (`1,219` IPOs), trains & benchmarks models with `TimeSeriesSplit(5)`, fetches live active/closed IPOs, and compares predictions against live reported GMP |
| `generate_dashboard.py` | Builds a self-contained, zero-CDN interactive heatmap HTML dashboard (live IPOs + `2025–26` + full `2020–26` market scopes) |
| `ipo_gmp_predictor.py` | General-purpose predictor for custom historical CSVs with full fundamental features (QIB/NII/Retail, P/E, ROE, Nifty return, VIX, sector) |
| `index.html` / `ipo_dashboard.html` | Generated standalone heatmap dashboard (ready for GitHub Pages) |
| `live_predictions.csv` | Latest live active & recently closed IPO predictions snapshot |
| `demo_synthetic_ipos.csv` | Synthetic CSV schema template for `ipo_gmp_predictor.py` |
| `.github/workflows/update-ipo-dashboard.yml` | Scheduled GitHub Actions workflow to refresh predictions & dashboard automatically |

## Quickstart

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt

# 1. Train on real historical IPO data & predict active + recently closed IPOs
python live_ipo_gmp_predictor.py --include-closed --save-csv live_predictions.csv

# 2. Generate standalone TradingView-style heatmap dashboard
python generate_dashboard.py --out index.html
```

Open `index.html` directly in any browser — no local server or internet connection required.

## CLI Options (`live_ipo_gmp_predictor.py`)

```bash
python live_ipo_gmp_predictor.py                   # Open IPOs only
python live_ipo_gmp_predictor.py --include-closed  # Open + recently closed IPOs
python live_ipo_gmp_predictor.py --refresh-data    # Re-download historical CSV & retrain
python live_ipo_gmp_predictor.py --retrain         # Force model retraining
python live_ipo_gmp_predictor.py --json            # Machine-readable JSON output
```

## Model Summary

Benchmarked chronologically via `TimeSeriesSplit(5)` on **1,219 real Indian IPOs** (`393` Mainboard, `826` SME | `2020-09-21` to `2026-05-19`):

| Model | MAE (%) | RMSE (%) | R² | Direction Acc |
| --- | ---: | ---: | ---: | ---: |
| **Huber** *(selected)* | 16.48 | 25.76 | 0.601 | 83.8% |
| GradientBoosting | 16.49 | 27.54 | 0.544 | 79.8% |
| RandomForest | 17.88 | 29.25 | 0.485 | 77.5% |
| Ridge | 18.38 | 26.82 | 0.567 | 82.9% |

- Segment MAE: **Mainboard 12.26%** | **SME 18.09%**
- Companion listing-gain model (`Huber`): **MAE 23.81%**, **R² 0.455**, **Direction Acc 76.5%**

## GitHub Pages & Auto-Refresh

1. Push this repository to GitHub (default branch `main`).
2. Go to **Settings → Pages → Build and deployment**, set **Source** to **GitHub Actions** *(no manual branch redeploys needed!)*.
3. Go to **Settings → Actions → General → Workflow permissions** and ensure **Read and write permissions** is enabled.
4. The workflow in `.github/workflows/update-ipo-dashboard.yml` runs automatically **every hour Mon–Fri (09:30 AM – 07:30 PM IST)**, commits updated data, and **deploys directly to GitHub Pages** — you can also trigger it anytime via **Actions → Update & Deploy IPO GMP Dashboard → Run workflow**.

## Data Sources

- Historical IPO GMP & listing data: [`amansingh2116/ipo_analysis`](https://github.com/amansingh2116/ipo_analysis) (`ipo_gmp_2019_2026_clean.csv`)
- Live active IPOs, issue sizes & median grey market quotes: [gmptoday.in](https://gmptoday.in/)
- Fresher live subscription cross-check: [ipoji.com](https://www.ipoji.com/ipo-gmp)

## Disclaimer

Grey market premiums (GMP) are **unofficial, unregulated OTC quotes** that fluctuate rapidly. Predictions for **Open** IPOs are based on mid-issue subscription numbers and can shift significantly before Day-3 closing. This project is strictly for **educational and informational purposes** — not financial advice.
