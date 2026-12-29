"""Indian IPO Grey Market Premium (GMP) Predictor.

Trains and compares scikit-learn regression pipelines to estimate an Indian
IPO's Grey Market Premium as a percentage of its upper price band (`gmp_pct`),
then converts the estimate into rupees and an approximate listing price range.

Note:
    Grey market premiums are unofficial, over-the-counter quotes that shift
    rapidly with market sentiment. Treat model outputs as rough statistical
    estimates, never as financial advice.

Usage examples:
    # Run with clearly labeled synthetic demo data
    python ipo_gmp_predictor.py

    # Export a synthetic CSV template showing the expected schema
    python ipo_gmp_predictor.py --export-demo-csv demo_synthetic_ipos.csv

    # Train on your own historical CSV and save the best model
    python ipo_gmp_predictor.py --data my_ipos.csv --save-model gmp_model.joblib

    # Predict interactively using a saved model
    python ipo_gmp_predictor.py --load-model gmp_model.joblib --predict

    # Predict from inline JSON or a JSON file
    python ipo_gmp_predictor.py --load-model gmp_model.joblib --input-json upcoming_ipo.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, TimeSeriesSplit, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Approximate two-sided 80% normal z-score for residual-based intervals.
Z_80 = 1.2816

RAW_NUMERIC_COLS = [
    "issue_price",
    "issue_size_cr",
    "fresh_issue_pct",
    "qib_sub",
    "nii_sub",
    "retail_sub",
    "total_sub",
    "pe_ratio",
    "sector_pe",
    "roe_pct",
    "revenue_growth_pct",
    "nifty_5d_return_pct",
    "india_vix",
]

ENGINEERED_NUMERIC_COLS = [
    "log_issue_size",
    "log_qib_sub",
    "log_nii_sub",
    "log_retail_sub",
    "log_total_sub",
    "pe_discount_pct",
]

NUMERIC_FEATURE_COLS = RAW_NUMERIC_COLS + ENGINEERED_NUMERIC_COLS
CATEGORICAL_FEATURE_COLS = ["sector", "ipo_type"]
MODEL_FEATURE_COLS = NUMERIC_FEATURE_COLS + CATEGORICAL_FEATURE_COLS

SECTORS = [
    "IT",
    "Fintech",
    "Pharma",
    "Manufacturing",
    "Consumer",
    "Energy",
    "Finance",
    "Infrastructure",
]

SECTOR_BASE_EFFECT = {
    "Fintech": 8.0,
    "IT": 6.5,
    "Manufacturing": 4.0,
    "Consumer": 3.5,
    "Pharma": 2.5,
    "Energy": 2.0,
    "Infrastructure": 1.0,
    "Finance": 0.0,
}

SECTOR_TYPICAL_PE = {
    "IT": 32.0,
    "Fintech": 45.0,
    "Pharma": 28.0,
    "Manufacturing": 30.0,
    "Consumer": 40.0,
    "Energy": 22.0,
    "Finance": 18.0,
    "Infrastructure": 24.0,
}

EXAMPLE_IPO = {
    "ipo_name": "Example Upcoming IPO",
    "issue_price": 450.0,
    "issue_size_cr": 1200.0,
    "fresh_issue_pct": 65.0,
    "qib_sub": 52.0,
    "nii_sub": 38.0,
    "retail_sub": 14.5,
    "total_sub": 34.2,
    "pe_ratio": 26.0,
    "sector_pe": 32.0,
    "roe_pct": 21.5,
    "revenue_growth_pct": 24.0,
    "nifty_5d_return_pct": 1.1,
    "india_vix": 13.8,
    "sector": "IT",
    "ipo_type": "Mainboard",
}


def generate_synthetic_ipos(n_samples: int = 300, seed: int = 42) -> pd.DataFrame:
    """Generate a synthetic Indian IPO dataset for demo/testing purposes."""
    rng = np.random.default_rng(seed)

    ipo_types = rng.choice(["Mainboard", "SME"], size=n_samples, p=[0.65, 0.35])
    sectors = rng.choice(SECTORS, size=n_samples)

    is_sme = ipo_types == "SME"
    issue_price = np.where(
        is_sme,
        rng.uniform(45, 280, size=n_samples),
        rng.uniform(120, 1800, size=n_samples),
    ).round(1)
    issue_size_cr = np.where(
        is_sme,
        rng.lognormal(mean=3.6, sigma=0.55, size=n_samples).clip(12, 180),
        rng.lognormal(mean=7.1, sigma=0.85, size=n_samples).clip(200, 18000),
    ).round(1)
    fresh_issue_pct = rng.uniform(0, 100, size=n_samples).round(1)

    # Right-skewed subscription multiples typical of Indian IPOs
    qib_sub = np.where(
        is_sme,
        rng.lognormal(mean=1.4, sigma=1.1, size=n_samples),
        rng.lognormal(mean=2.5, sigma=1.35, size=n_samples),
    ).clip(0.2, 260.0).round(2)
    nii_sub = np.where(
        is_sme,
        rng.lognormal(mean=2.8, sigma=1.25, size=n_samples),
        rng.lognormal(mean=2.3, sigma=1.25, size=n_samples),
    ).clip(0.2, 420.0).round(2)
    retail_sub = np.where(
        is_sme,
        rng.lognormal(mean=2.6, sigma=1.15, size=n_samples),
        rng.lognormal(mean=1.6, sigma=1.05, size=n_samples),
    ).clip(0.1, 300.0).round(2)

    # Weighted blend resembling standard Mainboard (50/15/35) vs SME mix
    total_sub = np.where(
        is_sme,
        0.2 * qib_sub + 0.4 * nii_sub + 0.4 * retail_sub,
        0.5 * qib_sub + 0.15 * nii_sub + 0.35 * retail_sub,
    ).round(2)

    sector_pe = np.array([SECTOR_TYPICAL_PE[s] for s in sectors]) * rng.uniform(
        0.85, 1.18, size=n_samples
    )
    sector_pe = sector_pe.round(1)
    pe_ratio = (sector_pe * rng.lognormal(mean=-0.02, sigma=0.35, size=n_samples)).clip(
        6.0, 140.0
    ).round(1)

    roe_pct = rng.normal(loc=17.5, scale=9.0, size=n_samples).clip(-15.0, 55.0).round(1)
    revenue_growth_pct = (
        rng.normal(loc=22.0, scale=18.0, size=n_samples).clip(-25.0, 110.0).round(1)
    )
    nifty_5d_return_pct = rng.normal(loc=0.4, scale=2.1, size=n_samples).clip(-6.5, 6.5).round(2)
    india_vix = rng.normal(loc=15.0, scale=3.8, size=n_samples).clip(9.0, 32.0).round(2)

    # Domain-inspired synthetic GMP% relationship + realistic grey market noise
    pe_discount_pct = np.clip((sector_pe - pe_ratio) / sector_pe * 100.0, -100.0, 80.0)
    sector_effect = np.array([SECTOR_BASE_EFFECT[s] for s in sectors])
    sme_effect = np.where(is_sme, 9.5, 0.0)

    gmp_pct = (
        -6.0
        + 10.5 * np.log1p(qib_sub)
        + 5.5 * np.log1p(nii_sub)
        + 4.5 * np.log1p(retail_sub)
        + 0.14 * fresh_issue_pct
        + 0.22 * pe_discount_pct
        + 0.35 * roe_pct
        + 0.18 * revenue_growth_pct
        + 3.2 * nifty_5d_return_pct
        - 0.85 * (india_vix - 14.0)
        - 1.6 * np.log1p(issue_size_cr / 100.0)
        + sector_effect
        + sme_effect
        + rng.normal(loc=0.0, scale=10.5, size=n_samples)
    )
    gmp_pct = np.clip(gmp_pct, -35.0, 160.0).round(2)
    gmp_rs = (issue_price * gmp_pct / 100.0).round(2)

    start_date = pd.Timestamp("2022-01-15")
    day_offsets = np.sort(rng.integers(0, 1750, size=n_samples))
    listing_dates = [
        (start_date + pd.Timedelta(days=int(d))).strftime("%Y-%m-%d") for d in day_offsets
    ]

    return pd.DataFrame(
        {
            "ipo_name": [f"Synthetic IPO {i + 1:03d}" for i in range(n_samples)],
            "listing_date": listing_dates,
            "issue_price": issue_price,
            "issue_size_cr": issue_size_cr,
            "fresh_issue_pct": fresh_issue_pct,
            "qib_sub": qib_sub,
            "nii_sub": nii_sub,
            "retail_sub": retail_sub,
            "total_sub": total_sub,
            "pe_ratio": pe_ratio,
            "sector_pe": sector_pe,
            "roe_pct": roe_pct,
            "revenue_growth_pct": revenue_growth_pct,
            "nifty_5d_return_pct": nifty_5d_return_pct,
            "india_vix": india_vix,
            "sector": sectors,
            "ipo_type": ipo_types,
            "gmp_pct": gmp_pct,
            "gmp_rs": gmp_rs,
        }
    )


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create transformed features identically for training and inference."""
    out = df.copy()

    for col in RAW_NUMERIC_COLS:
        if col not in out.columns:
            out[col] = np.nan
        out[col] = pd.to_numeric(out[col], errors="coerce")

    for col in CATEGORICAL_FEATURE_COLS:
        if col not in out.columns:
            out[col] = "Unknown"
        out[col] = out[col].fillna("Unknown").astype(str).str.strip()

    # If total_sub is omitted at prediction time, approximate from category buckets
    missing_total = out["total_sub"].isna() & out[["qib_sub", "nii_sub", "retail_sub"]].notna().any(axis=1)
    if missing_total.any():
        is_sme = out.loc[missing_total, "ipo_type"].str.lower() == "sme"
        q = out.loc[missing_total, "qib_sub"].fillna(0.0)
        n = out.loc[missing_total, "nii_sub"].fillna(0.0)
        r = out.loc[missing_total, "retail_sub"].fillna(0.0)
        out.loc[missing_total, "total_sub"] = np.where(
            is_sme,
            0.2 * q + 0.4 * n + 0.4 * r,
            0.5 * q + 0.15 * n + 0.35 * r,
        )

    out["log_issue_size"] = np.log1p(out["issue_size_cr"].clip(lower=0))
    out["log_qib_sub"] = np.log1p(out["qib_sub"].clip(lower=0))
    out["log_nii_sub"] = np.log1p(out["nii_sub"].clip(lower=0))
    out["log_retail_sub"] = np.log1p(out["retail_sub"].clip(lower=0))
    out["log_total_sub"] = np.log1p(out["total_sub"].clip(lower=0))

    denom = out["sector_pe"].where(out["sector_pe"] > 0)
    out["pe_discount_pct"] = ((denom - out["pe_ratio"]) / denom * 100.0).clip(-150.0, 95.0)

    return out


def load_training_data(csv_path: Path | None, samples: int, target_col: str) -> tuple[pd.DataFrame, pd.Series, str]:
    """Load historical IPO CSV or fall back to synthetic demo data."""
    if csv_path is None:
        df = generate_synthetic_ipos(n_samples=samples)
        return df, df["gmp_pct"].astype(float), "synthetic_demo"

    if not csv_path.exists():
        raise FileNotFoundError(f"Data file not found: {csv_path}")

    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError(f"Data file is empty: {csv_path}")

    if target_col in df.columns:
        y = pd.to_numeric(df[target_col], errors="coerce")
    elif target_col == "gmp_pct" and "gmp_rs" in df.columns and "issue_price" in df.columns:
        price = pd.to_numeric(df["issue_price"], errors="coerce")
        gmp_rs = pd.to_numeric(df["gmp_rs"], errors="coerce")
        y = (gmp_rs / price.where(price > 0)) * 100.0
    else:
        raise ValueError(
            f"Target column '{target_col}' not found in {csv_path}. "
            "Provide 'gmp_pct', or both 'gmp_rs' and 'issue_price'."
        )

    valid_mask = y.notna() & np.isfinite(y)
    df = df.loc[valid_mask].reset_index(drop=True)
    y = y.loc[valid_mask].reset_index(drop=True)

    if len(df) < 10:
        raise ValueError(f"Need at least 10 valid rows to train, got {len(df)}.")

    # Sort chronologically if a listing_date column is present
    if "listing_date" in df.columns:
        parsed_dates = pd.to_datetime(df["listing_date"], errors="coerce")
        if parsed_dates.notna().sum() >= len(df) * 0.8:
            order = parsed_dates.argsort(kind="mergesort")
            df = df.iloc[order].reset_index(drop=True)
            y = y.iloc[order].reset_index(drop=True)

    return df, y.astype(float), f"csv:{csv_path.name}"


def build_preprocessor() -> ColumnTransformer:
    """Build imputation + scaling/encoding preprocessing pipeline."""
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_FEATURE_COLS),
            ("cat", categorical_pipe, CATEGORICAL_FEATURE_COLS),
        ]
    )


def get_candidate_models() -> dict[str, Pipeline]:
    """Return regression pipelines to benchmark."""
    return {
        "Ridge": Pipeline(
            steps=[
                ("prep", build_preprocessor()),
                ("model", Ridge(alpha=1.0)),
            ]
        ),
        "RandomForest": Pipeline(
            steps=[
                ("prep", build_preprocessor()),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=250,
                        max_depth=10,
                        min_samples_leaf=3,
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "GradientBoosting": Pipeline(
            steps=[
                ("prep", build_preprocessor()),
                (
                    "model",
                    GradientBoostingRegressor(
                        n_estimators=200,
                        learning_rate=0.05,
                        max_depth=3,
                        subsample=0.85,
                        random_state=42,
                    ),
                ),
            ]
        ),
    }


def make_cv_splitter(df: pd.DataFrame) -> tuple[Any, str]:
    """Choose TimeSeriesSplit when dates are available, else KFold."""
    n_samples = len(df)
    has_dates = False
    if "listing_date" in df.columns:
        parsed = pd.to_datetime(df["listing_date"], errors="coerce")
        has_dates = parsed.notna().sum() >= n_samples * 0.8

    if has_dates and n_samples >= 24:
        n_splits = min(5, max(3, n_samples // 30))
        return TimeSeriesSplit(n_splits=n_splits), f"TimeSeriesSplit({n_splits})"

    n_splits = min(5, max(2, n_samples // 5))
    return KFold(n_splits=n_splits, shuffle=True, random_state=42), f"KFold({n_splits})"


def train_and_evaluate(df: pd.DataFrame, y: pd.Series) -> dict[str, Any]:
    """Benchmark candidate models via CV and refit the best pipeline on all data."""
    X = engineer_features(df)[MODEL_FEATURE_COLS]
    cv, cv_label = make_cv_splitter(df)
    candidates = get_candidate_models()

    results: list[dict[str, Any]] = []
    best_name = ""
    best_mae = math.inf
    best_residual_std = 0.0

    for name, pipe in candidates.items():
        if isinstance(cv, TimeSeriesSplit):
            # TimeSeriesSplit does not cover the earliest fold in cross_val_predict.
            y_true_parts: list[np.ndarray] = []
            y_pred_parts: list[np.ndarray] = []
            for train_idx, test_idx in cv.split(X):
                pipe.fit(X.iloc[train_idx], y.iloc[train_idx])
                y_pred_parts.append(pipe.predict(X.iloc[test_idx]))
                y_true_parts.append(y.iloc[test_idx].to_numpy())
            y_eval = np.concatenate(y_true_parts)
            preds = np.concatenate(y_pred_parts)
        else:
            y_eval = y.to_numpy()
            preds = cross_val_predict(pipe, X, y, cv=cv)

        mae = float(mean_absolute_error(y_eval, preds))
        rmse = float(np.sqrt(mean_squared_error(y_eval, preds)))
        r2 = float(r2_score(y_eval, preds))
        resid_std = float(np.std(y_eval - preds, ddof=1)) if len(y_eval) > 2 else rmse

        results.append(
            {
                "model": name,
                "mae_pct": round(mae, 2),
                "rmse_pct": round(rmse, 2),
                "r2": round(r2, 3),
                "residual_std": round(resid_std, 2),
            }
        )
        if mae < best_mae:
            best_mae = mae
            best_name = name
            best_residual_std = resid_std

    best_pipeline = candidates[best_name]
    best_pipeline.fit(X, y)

    # Permutation importance across model feature columns
    perm = permutation_importance(
        best_pipeline,
        X,
        y,
        n_repeats=8,
        random_state=42,
        scoring="neg_mean_absolute_error",
    )
    importances = sorted(
        zip(X.columns, perm.importances_mean),
        key=lambda item: item[1],
        reverse=True,
    )

    return {
        "best_model_name": best_name,
        "pipeline": best_pipeline,
        "cv_strategy": cv_label,
        "metrics": sorted(results, key=lambda r: r["mae_pct"]),
        "residual_std": best_residual_std,
        "top_features": [(col, round(float(score), 3)) for col, score in importances[:8]],
        "n_samples": len(df),
    }


def predict_single_ipo(artifact: dict[str, Any], ipo: dict[str, Any]) -> dict[str, Any]:
    """Predict GMP %, GMP in ₹, and estimated listing price range for one IPO."""
    df = pd.DataFrame([ipo])
    X = engineer_features(df)[MODEL_FEATURE_COLS]
    pred_gmp_pct = float(artifact["pipeline"].predict(X)[0])
    margin = Z_80 * float(artifact["residual_std"])

    low_pct = pred_gmp_pct - margin
    high_pct = pred_gmp_pct + margin

    issue_price = float(ipo.get("issue_price", 0.0) or 0.0)
    result: dict[str, Any] = {
        "ipo_name": ipo.get("ipo_name", "Unnamed IPO"),
        "issue_price_rs": issue_price if issue_price > 0 else None,
        "predicted_gmp_pct": round(pred_gmp_pct, 2),
        "approx_80pct_range_pct": [round(low_pct, 2), round(high_pct, 2)],
    }
    if issue_price > 0:
        result["predicted_gmp_rs"] = round(issue_price * pred_gmp_pct / 100.0, 2)
        result["approx_80pct_range_rs"] = [
            round(issue_price * low_pct / 100.0, 2),
            round(issue_price * high_pct / 100.0, 2),
        ]
        result["estimated_listing_price_rs"] = round(issue_price * (1.0 + pred_gmp_pct / 100.0), 2)
    return result


def print_training_report(artifact: dict[str, Any]) -> None:
    """Print model benchmark metrics and top predictive drivers."""
    print(f"\nData source : {artifact['data_source']} ({artifact['n_samples']} IPOs)")
    if artifact["data_source"] == "synthetic_demo":
        print("  [DEMO MODE] Trained on synthetic data. Pass --data <csv> for real IPO data.")
    print(f"CV strategy : {artifact['cv_strategy']}")
    print("\nModel comparison (lower MAE/RMSE is better):")
    print(f"  {'Model':<18} {'MAE (%)':>9} {'RMSE (%)':>10} {'R2':>8}")
    print("  " + "-" * 47)
    for row in artifact["metrics"]:
        marker = " *" if row["model"] == artifact["best_model_name"] else ""
        print(
            f"  {row['model']:<18} {row['mae_pct']:>9.2f} {row['rmse_pct']:>10.2f} {row['r2']:>8.3f}{marker}"
        )
    print(f"\nSelected model: {artifact['best_model_name']} (residual std: {artifact['residual_std']:.2f} pts)")
    print("\nTop drivers (in-sample permutation MAE impact):")
    for col, score in artifact["top_features"]:
        print(f"  - {col:<22} +{score:.3f} MAE pts")


def print_prediction(pred: dict[str, Any], data_source: str) -> None:
    """Pretty-print a single IPO GMP prediction."""
    print(f"\nPrediction for: {pred['ipo_name']}")
    if data_source == "synthetic_demo":
        print("  [DEMO ESTIMATE — model trained on synthetic data]")
    low_pct, high_pct = pred["approx_80pct_range_pct"]
    print(f"  Estimated GMP (%)      : {pred['predicted_gmp_pct']:+.2f}%  (approx 80% range: {low_pct:+.2f}% to {high_pct:+.2f}%)")
    if pred.get("issue_price_rs") is not None:
        low_rs, high_rs = pred["approx_80pct_range_rs"]
        print(f"  Issue Price (upper)    : Rs. {pred['issue_price_rs']:,.2f}")
        print(f"  Estimated GMP (Rs.)    : Rs. {pred['predicted_gmp_rs']:+,.2f}  (range: Rs. {low_rs:+,.2f} to {high_rs:+,.2f})")
        print(f"  Est. Listing Price     : Rs. {pred['estimated_listing_price_rs']:,.2f}")
    print("  Note: GMP is unofficial and volatile; use as a rough indicator only.")


def _prompt_float(label: str, default: float | None = None, required: bool = False) -> float | None:
    suffix = f" [{default}]" if default is not None else " [blank=skip]"
    while True:
        raw = input(f"{label}{suffix}: ").strip()
        if not raw:
            if default is not None:
                return default
            if not required:
                return None
            print("  Please enter a number.")
            continue
        try:
            return float(raw)
        except ValueError:
            print("  Invalid number, try again.")


def prompt_ipo_interactively() -> dict[str, Any]:
    """Collect upcoming IPO attributes from the terminal."""
    print("\nEnter upcoming IPO details:")
    name = input("IPO Name [Upcoming IPO]: ").strip() or "Upcoming IPO"
    ipo_type = input(f"IPO Type (Mainboard/SME) [Mainboard]: ").strip() or "Mainboard"
    sector = input(f"Sector ({'/'.join(SECTORS)}) [IT]: ").strip() or "IT"
    issue_price = _prompt_float("Upper Issue Price (Rs.)", required=True)
    issue_size_cr = _prompt_float("Issue Size (Rs. Cr)", default=1000.0)
    fresh_issue_pct = _prompt_float("Fresh Issue (%)", default=50.0)
    qib_sub = _prompt_float("QIB Subscription (x)", default=10.0)
    nii_sub = _prompt_float("NII/HNI Subscription (x)", default=10.0)
    retail_sub = _prompt_float("Retail Subscription (x)", default=5.0)
    total_sub = _prompt_float("Total Subscription (x, blank=auto)")
    pe_ratio = _prompt_float("Post-issue P/E ratio")
    sector_pe = _prompt_float("Sector avg P/E ratio", default=SECTOR_TYPICAL_PE.get(sector, 28.0))
    roe_pct = _prompt_float("ROE (%)")
    revenue_growth_pct = _prompt_float("YoY Revenue Growth (%)")
    nifty_5d_return_pct = _prompt_float("Nifty 50 5-day return (%)", default=0.0)
    india_vix = _prompt_float("India VIX", default=14.0)

    return {
        "ipo_name": name,
        "ipo_type": ipo_type,
        "sector": sector,
        "issue_price": issue_price,
        "issue_size_cr": issue_size_cr,
        "fresh_issue_pct": fresh_issue_pct,
        "qib_sub": qib_sub,
        "nii_sub": nii_sub,
        "retail_sub": retail_sub,
        "total_sub": total_sub,
        "pe_ratio": pe_ratio,
        "sector_pe": sector_pe,
        "roe_pct": roe_pct,
        "revenue_growth_pct": revenue_growth_pct,
        "nifty_5d_return_pct": nifty_5d_return_pct,
        "india_vix": india_vix,
    }


def load_json_input(value: str) -> dict[str, Any]:
    """Load an IPO dict from either a JSON file path or an inline JSON string."""
    candidate = Path(value)
    if candidate.exists() and candidate.is_file():
        data = json.loads(candidate.read_text(encoding="utf-8"))
    else:
        data = json.loads(value)
    if not isinstance(data, dict):
        raise ValueError("--input-json must represent a JSON object.")
    return data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict Indian IPO GMP (%) and Rs. estimate.")
    parser.add_argument("--data", type=Path, default=None, help="Historical Indian IPO CSV path.")
    parser.add_argument("--target-col", type=str, default="gmp_pct", help="Target column name (default: gmp_pct).")
    parser.add_argument("--samples", type=int, default=300, help="Synthetic sample count in demo mode.")
    parser.add_argument("--export-demo-csv", type=Path, default=None, help="Export synthetic template CSV and exit.")
    parser.add_argument("--save-model", type=Path, default=None, help="Save trained model artifact (.joblib).")
    parser.add_argument("--load-model", type=Path, default=None, help="Load existing model artifact (.joblib).")
    parser.add_argument("--predict", action="store_true", help="Interactively predict GMP for an upcoming IPO.")
    parser.add_argument("--input-json", type=str, default=None, help="JSON string or path to JSON file for prediction.")
    parser.add_argument("--no-demo-predict", action="store_true", help="Skip example prediction after training.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.export_demo_csv is not None:
        demo_df = generate_synthetic_ipos(n_samples=args.samples)
        args.export_demo_csv.parent.mkdir(parents=True, exist_ok=True)
        demo_df.to_csv(args.export_demo_csv, index=False)
        print(f"Exported synthetic template CSV ({len(demo_df)} rows) to: {args.export_demo_csv}")
        return 0

    if args.load_model is not None:
        if not args.load_model.exists():
            print(f"Error: model file not found: {args.load_model}", file=sys.stderr)
            return 1
        artifact = joblib.load(args.load_model)
        print(
            f"Loaded model '{artifact['best_model_name']}' "
            f"(source: {artifact['data_source']}, n={artifact['n_samples']})"
        )
    else:
        df, y, data_source = load_training_data(args.data, args.samples, args.target_col)
        artifact = train_and_evaluate(df, y)
        artifact["data_source"] = data_source
        print_training_report(artifact)

        if args.save_model is not None:
            args.save_model.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(artifact, args.save_model)
            print(f"\nSaved model artifact to: {args.save_model}")

    if args.input_json is not None:
        ipo = load_json_input(args.input_json)
        print_prediction(predict_single_ipo(artifact, ipo), artifact["data_source"])
    elif args.predict:
        ipo = prompt_ipo_interactively()
        print_prediction(predict_single_ipo(artifact, ipo), artifact["data_source"])
    elif args.load_model is None and not args.no_demo_predict:
        print_prediction(predict_single_ipo(artifact, EXAMPLE_IPO), artifact["data_source"])

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
