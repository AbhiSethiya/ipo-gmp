"""Generate a TradingView-style Heatmap HTML dashboard for Indian IPO GMP stats.

Reads:
  - live_predictions.csv
  - data/real_ipo_history.csv
  - data/live_gmp_model.joblib

Outputs:
  - ipo_dashboard.html (zero external CDN dependencies; works offline via file://)

Usage:
    python generate_dashboard.py
    python generate_dashboard.py --out custom_dashboard.html
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from live_ipo_gmp_predictor import (
    DEFAULT_CACHE_PATH,
    DEFAULT_MODEL_PATH,
    load_historical_data,
)

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_PRED_CSV = BASE_DIR / "live_predictions.csv"
DEFAULT_OUT_HTML = BASE_DIR / "ipo_dashboard.html"


def _clean_val(v: Any, digits: int = 2) -> Any:
    if v is None:
        return None
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    if isinstance(v, (np.floating,)):
        fv = float(v)
        return None if (math.isnan(fv) or math.isinf(fv)) else round(fv, digits)
    if isinstance(v, (np.integer,)):
        return int(v)
    return v


def _parse_list(val: Any) -> list[float] | None:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return None
    if isinstance(val, list):
        return [round(float(x), 2) for x in val]
    try:
        parsed = ast.literal_eval(str(val))
        if isinstance(parsed, (list, tuple)) and len(parsed) == 2:
            return [round(float(parsed[0]), 2), round(float(parsed[1]), 2)]
    except (ValueError, SyntaxError):
        return None
    return None


def _make_ticker(name: str) -> str:
    """Create a crisp short code/ticker for treemap tiles (e.g. 'Conceptia Technologies' -> 'CONCEPT')."""
    cleaned = re.sub(r"\b(ipo|sme|limited|ltd|india|industries|industry|technologies|tech|private|pvt)\b", " ", name, flags=re.I)
    cleaned = re.sub(r"[^A-Za-z0-9\s]", " ", cleaned)
    words = [w.upper() for w in cleaned.split() if w]
    if not words:
        return name[:6].upper()
    if len(words) == 1:
        return words[0][:7]
    if len(words[0]) <= 5 and len(words) >= 2:
        return words[0]
    return words[0][:6]


def _make_initials(name: str) -> str:
    cleaned = re.sub(r"\b(ipo|sme|limited|ltd|india|private|pvt)\b", " ", name, flags=re.I)
    words = [w for w in re.split(r"[^A-Za-z0-9]+", cleaned) if w]
    if not words:
        return "IP"
    if len(words) == 1:
        return words[0][:2].upper()
    return (words[0][0] + words[1][0]).upper()


def _bucket_for_sub(sub: float | None) -> str:
    if sub is None:
        return "<2x"
    if sub < 2:
        return "<2x"
    if sub < 5:
        return "2-5x"
    if sub < 10:
        return "5-10x"
    if sub < 25:
        return "10-25x"
    if sub < 50:
        return "25-50x"
    if sub < 100:
        return "50-100x"
    return "100x+"


def build_payload(pred_csv: Path, cache_csv: Path, model_path: Path) -> dict[str, Any]:
    pred_df = pd.read_csv(pred_csv)
    live_ipos: list[dict[str, Any]] = []
    for _, row in pred_df.iterrows():
        name = str(row["ipo_name"]).strip()
        tracker_range = (
            "" if pd.isna(row.get("tracker_range")) else str(row.get("tracker_range")).strip().rstrip(".")
        )
        tracker_min = None
        tracker_max = None
        if tracker_range:
            nums = re.findall(r"-?\d+(?:\.\d+)?", tracker_range.replace("−", "-").replace(",", ""))
            if len(nums) >= 2:
                tracker_min, tracker_max = float(nums[0]), float(nums[1])
        issue_price = _clean_val(row.get("issue_price"))
        tracker_pct_range = None
        if tracker_min is not None and tracker_max is not None and issue_price and issue_price > 0:
            tracker_pct_range = [
                round(tracker_min / issue_price * 100.0, 2),
                round(tracker_max / issue_price * 100.0, 2),
            ]
        total_sub = _clean_val(row.get("total_sub"))
        live_ipos.append(
            {
                "id": f"live-{len(live_ipos)}",
                "scope": "live",
                "ipo_name": name,
                "ticker": _make_ticker(name),
                "initials": _make_initials(name),
                "url": str(row.get("url", "")),
                "status": str(row["status"]).strip(),
                "ipo_type": str(row["ipo_type"]).strip(),
                "year": 2026,
                "issue_price": issue_price,
                "price_band": "" if pd.isna(row.get("price_band")) else str(row.get("price_band")).strip(),
                "issue_size_cr": _clean_val(row.get("issue_size_cr")),
                "total_sub": total_sub,
                "sub_bucket": _bucket_for_sub(total_sub),
                "sub_source": "" if pd.isna(row.get("sub_source")) else str(row.get("sub_source")).strip(),
                "qib_sub": _clean_val(row.get("qib_sub")),
                "nii_sub": _clean_val(row.get("nii_sub")),
                "retail_sub": _clean_val(row.get("retail_sub")),
                "pe_ratio": _clean_val(row.get("pe_ratio")),
                "market_gmp_rs": _clean_val(row.get("market_gmp_rs")),
                "market_gmp_pct": _clean_val(row.get("market_gmp_pct")),
                "tracker_count": _clean_val(row.get("tracker_count"), 0),
                "tracker_range": tracker_range,
                "tracker_pct_range": tracker_pct_range,
                "pred_gmp_pct": _clean_val(row.get("pred_gmp_pct")),
                "pred_gmp_rs": _clean_val(row.get("pred_gmp_rs")),
                "pred_range_pct": _parse_list(row.get("pred_range_pct")),
                "pred_range_rs": _parse_list(row.get("pred_range_rs")),
                "pred_listing_gain_pct": _clean_val(row.get("pred_listing_gain_pct")),
                "est_listing_price_rs": _clean_val(row.get("est_listing_price_rs")),
                "diff_vs_market_pct": _clean_val(row.get("diff_vs_market_pct")),
            }
        )

    art = joblib.load(model_path)
    hist_df = load_historical_data(cache_csv, refresh=False)
    hist_df["year"] = hist_df["listing_date"].dt.year

    # Build compact historical list (for dense TradingView-style market heatmap mode!)
    historical_ipos: list[dict[str, Any]] = []
    # Sort newest first so 2025-2026 subset is easy to slice
    hist_sorted = hist_df.sort_values("listing_date", ascending=False).reset_index(drop=True)
    for idx, row in hist_sorted.iterrows():
        name = re.sub(r"\s+(IPO|SME)\s*$", "", str(row["ipo_name"]).strip(), flags=re.I).strip()
        price = float(row["issue_price"])
        gmp_rs = float(row["gmp_rs"])
        gmp_pct = float(row["gmp_pct"])
        list_pct = _clean_val(row.get("actual_listing_gain_pct"))
        sub = _clean_val(row["total_sub"])
        historical_ipos.append(
            {
                "id": f"hist-{idx}",
                "scope": "hist",
                "ipo_name": name,
                "ticker": _make_ticker(name),
                "initials": _make_initials(name),
                "status": "Listed",
                "ipo_type": str(row["ipo_type"]),
                "year": int(row["year"]),
                "listing_date": row["listing_date"].strftime("%d %b %Y"),
                "issue_price": round(price, 1),
                "issue_size_cr": round(float(row["issue_size_cr"]), 1),
                "total_sub": sub,
                "sub_bucket": _bucket_for_sub(sub),
                "market_gmp_rs": round(gmp_rs, 1),
                "market_gmp_pct": round(gmp_pct, 2),
                "actual_listing_gain_pct": list_pct,
                "est_listing_price_rs": round(price * (1.0 + (list_pct or 0.0) / 100.0), 1)
                if list_pct is not None
                else None,
            }
        )

    yearly: list[dict[str, Any]] = []
    for yr, grp in hist_df.groupby("year"):
        yearly.append(
            {
                "year": int(yr),
                "count": int(len(grp)),
                "mainboard": int((grp["ipo_type"] == "Mainboard").sum()),
                "sme": int((grp["ipo_type"] == "SME").sum()),
                "med_gmp": round(float(grp["gmp_pct"].median()), 2),
                "med_list": round(float(grp["actual_listing_gain_pct"].median()), 2),
            }
        )

    bins = [0, 2, 5, 10, 25, 50, 100, 100000]
    labels = ["<2x", "2-5x", "5-10x", "10-25x", "25-50x", "50-100x", "100x+"]
    hist_df["sub_bucket"] = pd.cut(hist_df["total_sub"], bins=bins, labels=labels, right=False)
    sub_buckets: list[dict[str, Any]] = []
    for lbl in labels:
        grp = hist_df[hist_df["sub_bucket"] == lbl]
        sub_buckets.append(
            {
                "bucket": lbl,
                "count": int(len(grp)),
                "med_gmp": round(float(grp["gmp_pct"].median()), 2) if len(grp) else 0.0,
                "med_list": round(float(grp["actual_listing_gain_pct"].median()), 2) if len(grp) else 0.0,
            }
        )

    valid_cal = hist_df.dropna(subset=["actual_listing_gain_pct"])
    return {
        "generated_at": datetime.now().astimezone().strftime("%d %b %Y, %I:%M %p IST"),
        "model_summary": {
            "n_samples": int(art["n_samples"]),
            "n_mainboard": int(art["n_mainboard"]),
            "n_sme": int(art["n_sme"]),
            "date_min": str(art["date_min"]),
            "date_max": str(art["date_max"]),
            "best_model": str(art["gmp_model"]["best_model_name"]),
            "gmp_metrics": art["gmp_model"]["metrics"],
            "segment_mae": art["gmp_model"]["segment_mae"],
            "segment_bounds_80": art["gmp_model"]["segment_bounds_80"],
            "listing_metrics": art["listing_model"]["metrics"][0],
        },
        "calibration": {
            "gmp_dir_match_pct": round(
                float(np.mean((valid_cal["gmp_pct"] > 0) == (valid_cal["actual_listing_gain_pct"] > 0)) * 100.0),
                1,
            ),
            "gmp_overest_pct": round(
                float(np.mean(valid_cal["gmp_pct"] > valid_cal["actual_listing_gain_pct"]) * 100.0),
                1,
            ),
            "gmp_median_bias_pct": round(
                float((valid_cal["gmp_pct"] - valid_cal["actual_listing_gain_pct"]).median()),
                2,
            ),
            "n_compared": int(len(valid_cal)),
        },
        "yearly": yearly,
        "sub_buckets": sub_buckets,
        "live_ipos": live_ipos,
        "historical_ipos": historical_ipos,
    }


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>IPO GMP Heatmap — Indian IPO Predictor</title>
  <style>
    :root {
      --bg: #ffffff;
      --surface: #ffffff;
      --surface-alt: #f8f9fd;
      --border: #e0e3eb;
      --border-strong: #c8cdd8;
      --text: #131722;
      --muted: #6a6d78;
      --chip-bg: #f0f3fa;
      --r3: #b22833;
      --r2: #f23645;
      --r1: #f77c80;
      --n0: #c3c8d1;
      --g1: #4da36f;
      --g2: #08995a;
      --g3: #066039;
    }

    * { box-sizing: border-box; }
    html, body {
      margin: 0;
      padding: 0;
      background: var(--bg);
      color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Trebuchet MS", Roboto, "Segoe UI", sans-serif;
      font-variant-numeric: tabular-nums;
      -webkit-font-smoothing: antialiased;
    }

    .app {
      display: flex;
      flex-direction: column;
      min-height: 100vh;
      padding: 16px 20px 18px;
    }

    /* Title */
    .top-title-row {
      display: flex;
      align-items: baseline;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 12px;
      flex-wrap: wrap;
    }
    .top-title-row h1 {
      margin: 0;
      font-size: 26px;
      font-weight: 700;
      letter-spacing: -0.02em;
      color: var(--text);
    }
    .top-meta {
      font-size: 12px;
      color: var(--muted);
    }

    /* TradingView Toolbar */
    .toolbar {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      padding: 7px 10px;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: var(--surface);
      margin-bottom: 12px;
      flex-wrap: wrap;
    }
    .tb-left, .tb-right {
      display: flex;
      align-items: center;
      gap: 6px;
      flex-wrap: wrap;
    }

    .tb-select-wrap {
      display: inline-flex;
      align-items: center;
      gap: 5px;
      border: 1px solid transparent;
      border-radius: 6px;
      padding: 4px 8px;
      font-size: 13px;
      color: var(--text);
      background: transparent;
      cursor: pointer;
    }
    .tb-select-wrap:hover { background: var(--chip-bg); }
    .tb-select-wrap svg { width: 15px; height: 15px; stroke: var(--muted); flex-shrink: 0; }
    .tb-select-wrap select {
      border: none;
      background: transparent;
      color: var(--text);
      font-family: inherit;
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
      outline: none;
      padding-right: 4px;
    }

    .tb-sep {
      width: 1px;
      height: 20px;
      background: var(--border);
      margin: 0 2px;
    }

    .tb-search {
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 5px 9px;
      font-size: 12.5px;
      color: var(--text);
      width: 155px;
      outline: none;
      font-family: inherit;
    }
    .tb-search:focus { border-color: #2962ff; }

    .tb-btn {
      display: inline-flex;
      align-items: center;
      gap: 5px;
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--text);
      border-radius: 6px;
      padding: 5px 9px;
      font-size: 12.5px;
      font-weight: 600;
      cursor: pointer;
      font-family: inherit;
    }
    .tb-btn:hover { background: var(--chip-bg); }
    .tb-btn.active {
      background: var(--text);
      color: #fff;
      border-color: var(--text);
    }

    /* Discrete Legend */
    .legend-bar {
      display: inline-flex;
      align-items: stretch;
      border-radius: 4px;
      overflow: hidden;
      font-size: 10.5px;
      font-weight: 700;
      color: #ffffff;
    }
    .legend-step {
      padding: 4px 7px;
      min-width: 39px;
      text-align: center;
      line-height: 1;
    }

    /* Heatmap Canvas */
    .heatmap-shell {
      position: relative;
      width: 100%;
      flex: 1 1 auto;
      min-height: 580px;
      background: #ffffff;
    }

    .group-header {
      position: absolute;
      display: flex;
      align-items: center;
      gap: 4px;
      padding: 0 4px;
      font-size: 12px;
      font-weight: 700;
      color: var(--text);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
      background: #ffffff;
      user-select: none;
    }
    .group-header .chev { color: var(--muted); font-weight: 400; font-size: 13px; }
    .group-header .gcount { color: var(--muted); font-weight: 500; font-size: 11px; margin-left: 3px; }

    .tile {
      position: absolute;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      text-align: center;
      color: #ffffff;
      cursor: pointer;
      overflow: hidden;
      padding: 3px;
      border: 1.5px solid #ffffff;
      transition: filter 0.1s ease, z-index 0s;
      user-select: none;
    }
    .tile:hover {
      filter: brightness(0.93);
      outline: 2px solid #131722;
      outline-offset: -2px;
      z-index: 20;
    }

    .tile-badge {
      display: flex;
      align-items: center;
      justify-content: center;
      border-radius: 50%;
      background: #ffffff;
      color: var(--text);
      font-weight: 800;
      letter-spacing: -0.02em;
      box-shadow: 0 1px 2px rgba(0, 0, 0, 0.14);
      flex-shrink: 0;
      line-height: 1;
    }

    .tile-ticker {
      font-weight: 800;
      letter-spacing: -0.01em;
      line-height: 1.1;
      text-shadow: 0 1px 1px rgba(0, 0, 0, 0.12);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
      max-width: 94%;
    }

    .tile-pct {
      font-weight: 600;
      line-height: 1.12;
      opacity: 0.96;
      white-space: nowrap;
    }

    .tile-sub {
      font-weight: 500;
      opacity: 0.88;
      white-space: nowrap;
      line-height: 1.1;
    }

    .tile-tag {
      position: absolute;
      top: 5px;
      right: 5px;
      font-size: 9px;
      font-weight: 700;
      letter-spacing: 0.04em;
      padding: 1px 5px;
      border-radius: 3px;
      background: rgba(19, 23, 34, 0.28);
      color: #ffffff;
      text-transform: uppercase;
    }

    /* Hover Tooltip */
    .tooltip {
      position: fixed;
      pointer-events: none;
      z-index: 90;
      background: #ffffff;
      color: var(--text);
      border: 1px solid var(--border-strong);
      border-radius: 8px;
      padding: 10px 12px;
      box-shadow: 0 8px 24px rgba(19, 23, 34, 0.14);
      min-width: 220px;
      font-size: 12px;
      display: none;
    }
    .tt-head {
      display: flex;
      align-items: center;
      gap: 8px;
      margin-bottom: 6px;
    }
    .tt-dot {
      width: 10px;
      height: 10px;
      border-radius: 50%;
      flex-shrink: 0;
    }
    .tt-name { font-weight: 700; font-size: 13px; }
    .tt-sub { color: var(--muted); font-size: 11px; }
    .tt-row {
      display: flex;
      justify-content: space-between;
      gap: 14px;
      padding: 2px 0;
    }
    .tt-row span:first-child { color: var(--muted); }
    .tt-row span:last-child { font-weight: 600; }

    /* List View Fallback */
    .list-view {
      display: none;
      border: 1px solid var(--border);
      border-radius: 8px;
      overflow-x: auto;
      background: #fff;
    }
    .list-view table {
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
    }
    .list-view th, .list-view td {
      padding: 10px 12px;
      border-bottom: 1px solid var(--border);
      text-align: left;
      white-space: nowrap;
    }
    .list-view th {
      color: var(--muted);
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      background: var(--surface-alt);
      cursor: pointer;
    }
    .list-view th.num, .list-view td.num { text-align: right; }
    .list-view tbody tr { cursor: pointer; }
    .list-view tbody tr:hover { background: var(--chip-bg); }

    .pill-val {
      display: inline-block;
      padding: 2px 8px;
      border-radius: 4px;
      color: #fff;
      font-weight: 700;
      font-size: 12px;
      min-width: 64px;
      text-align: center;
    }

    /* Footer note */
    .foot-note {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      flex-wrap: wrap;
      margin-top: 10px;
      font-size: 11.5px;
      color: var(--muted);
    }

    /* Full Detail Modal (same TradingView crisp white/red/green aesthetic!) */
    .backdrop {
      position: fixed;
      inset: 0;
      background: rgba(19, 23, 34, 0.42);
      z-index: 120;
      display: none;
      align-items: center;
      justify-content: center;
      padding: 18px;
    }
    .backdrop.open { display: flex; }

    .modal {
      width: 100%;
      max-width: 780px;
      max-height: 92vh;
      overflow-y: auto;
      background: #ffffff;
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 10px;
      box-shadow: 0 20px 56px rgba(19, 23, 34, 0.28);
    }
    .modal-wide { max-width: 900px; }

    .modal-top {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      padding: 16px 20px;
      border-bottom: 1px solid var(--border);
      position: sticky;
      top: 0;
      background: #ffffff;
      z-index: 5;
    }
    .modal-identity {
      display: flex;
      align-items: center;
      gap: 13px;
      min-width: 0;
    }
    .modal-logo {
      width: 48px;
      height: 48px;
      border-radius: 50%;
      display: flex;
      align-items: center;
      justify-content: center;
      color: #ffffff;
      font-weight: 800;
      font-size: 18px;
      flex-shrink: 0;
    }
    .modal-title {
      margin: 0;
      font-size: 20px;
      font-weight: 700;
      letter-spacing: -0.015em;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .modal-tags {
      display: flex;
      align-items: center;
      gap: 6px;
      margin-top: 3px;
      flex-wrap: wrap;
    }
    .tag {
      font-size: 11px;
      font-weight: 700;
      padding: 2px 7px;
      border-radius: 4px;
      background: var(--chip-bg);
      color: var(--text);
      border: 1px solid var(--border);
    }
    .tag-open { background: #fff5e5; color: #9a5700; border-color: #f4d098; }
    .tag-closed { background: #edf3ff; color: #1d4ed8; border-color: #c7d9fc; }

    .modal-nav {
      display: flex;
      align-items: center;
      gap: 6px;
      flex-shrink: 0;
    }
    .icon-btn {
      width: 32px;
      height: 32px;
      border: 1px solid var(--border);
      background: #fff;
      color: var(--text);
      border-radius: 6px;
      cursor: pointer;
      font-size: 15px;
      display: inline-flex;
      align-items: center;
      justify-content: center;
    }
    .icon-btn:hover { background: var(--chip-bg); }

    .hero-strip {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
      gap: 1px;
      background: var(--border);
      border-bottom: 1px solid var(--border);
    }
    .hero-cell {
      padding: 15px 18px;
      background: #ffffff;
    }
    .hero-cell.colored { color: #ffffff; }
    .hero-k {
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      font-weight: 700;
      opacity: 0.85;
      margin-bottom: 4px;
    }
    .hero-v {
      font-size: 24px;
      font-weight: 800;
      letter-spacing: -0.02em;
      line-height: 1.1;
    }
    .hero-sub {
      font-size: 12px;
      margin-top: 3px;
      opacity: 0.9;
    }

    .modal-body {
      padding: 18px 20px 22px;
    }
    .sec-title {
      font-size: 12px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--muted);
      margin: 0 0 10px;
    }
    .section-block {
      margin-bottom: 20px;
    }
    .section-block:last-child { margin-bottom: 0; }

    .detail-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
      gap: 1px;
      background: var(--border);
      border: 1px solid var(--border);
      border-radius: 6px;
      overflow: hidden;
    }
    .dg-cell {
      background: #fff;
      padding: 11px 13px;
    }
    .dg-k { font-size: 11px; color: var(--muted); margin-bottom: 2px; }
    .dg-v { font-size: 14.5px; font-weight: 700; color: var(--text); }

    .sub-bars {
      display: grid;
      gap: 9px;
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 12px 14px;
      background: var(--surface-alt);
    }
    .sub-bar-row {
      display: grid;
      grid-template-columns: 76px 1fr 66px;
      align-items: center;
      gap: 10px;
      font-size: 12.5px;
    }
    .sub-bar-track {
      height: 10px;
      background: #e6e9f2;
      border-radius: 2px;
      overflow: hidden;
    }
    .sub-bar-fill { height: 100%; }

    .ctx-banner {
      border: 1px solid var(--border);
      border-left: 4px solid var(--g2);
      background: var(--surface-alt);
      border-radius: 6px;
      padding: 11px 14px;
      font-size: 13px;
      color: var(--text);
    }

    .ext-link {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 7px 13px;
      border-radius: 6px;
      background: var(--text);
      color: #ffffff;
      text-decoration: none;
      font-size: 12.5px;
      font-weight: 600;
    }
    .ext-link:hover { opacity: 0.9; }

    .stats-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
      gap: 16px;
    }
    .stats-card {
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 14px 16px;
      background: #fff;
    }
    .stats-card h3 {
      margin: 0 0 8px;
      font-size: 13.5px;
      font-weight: 700;
    }
    .mini-table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
    .mini-table th, .mini-table td {
      padding: 7px 8px;
      border-bottom: 1px solid var(--border);
      text-align: left;
    }
    .mini-table th { color: var(--muted); font-size: 11px; text-transform: uppercase; }
    .mini-table th.num, .mini-table td.num { text-align: right; }
  </style>
</head>
<body>
  <div class="app">
    <div class="top-title-row">
      <h1>IPO GMP Heatmap</h1>
      <div class="top-meta" id="topMeta"></div>
    </div>

    <div class="toolbar">
      <div class="tb-left">
        <label class="tb-select-wrap" title="Dataset scope">
          <svg viewBox="0 0 24 24" fill="none" stroke-width="2"><circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3a14 14 0 0 1 0 18M12 3a14 14 0 0 0 0 18"/></svg>
          <select id="scopeSel">
            <option value="live">Live Active IPOs (9)</option>
            <option value="recent">2025–2026 Market (452)</option>
            <option value="all">All Historical 2020–26 (1,219)</option>
          </select>
        </label>

        <div class="tb-sep"></div>

        <label class="tb-select-wrap" title="Tile area represents">
          <svg viewBox="0 0 24 24" fill="none" stroke-width="2"><path d="M15 3h6v6M9 21H3v-6M21 3l-7 7M3 21l7-7"/></svg>
          <select id="sizeSel">
            <option value="issue_size_cr">Issue size</option>
            <option value="total_sub">Subscription (×)</option>
            <option value="equal">Equal size</option>
          </select>
        </label>

        <label class="tb-select-wrap" title="Tile color metric">
          <svg viewBox="0 0 24 24" fill="none" stroke-width="2"><rect x="3" y="3" width="7" height="7" fill="#f23645" stroke="none"/><rect x="14" y="3" width="7" height="7" fill="#08995a" stroke="none"/><rect x="3" y="14" width="7" height="7" fill="#066039" stroke="none"/><rect x="14" y="14" width="7" height="7" fill="#c3c8d1" stroke="none"/></svg>
          <select id="colorSel">
            <option value="pred_gmp_pct">Pred GMP, %</option>
            <option value="market_gmp_pct">Market GMP, %</option>
            <option value="pred_listing_gain_pct">Listing Gain, %</option>
            <option value="diff_vs_market_pct">Model − Mkt, pts</option>
          </select>
        </label>

        <label class="tb-select-wrap" title="Group tiles by">
          <svg viewBox="0 0 24 24" fill="none" stroke-width="2"><rect x="3" y="3" width="7" height="9"/><rect x="14" y="3" width="7" height="5"/><rect x="14" y="12" width="7" height="9"/><rect x="3" y="16" width="7" height="5"/></svg>
          <select id="groupSel">
            <option value="status_type">Status &amp; Segment</option>
            <option value="ipo_type">Segment (MB/SME)</option>
            <option value="status">Status</option>
            <option value="year">Year</option>
            <option value="none">No grouping</option>
          </select>
        </label>

        <div class="tb-sep"></div>

        <input id="searchInput" class="tb-search" type="search" placeholder="Search IPO..." />
      </div>

      <div class="tb-right">
        <button id="viewToggleBtn" class="tb-btn" type="button" title="Toggle heatmap / table">Table</button>
        <button id="statsBtn" class="tb-btn" type="button" title="Model benchmark & historical stats">Model Stats</button>
        <div class="legend-bar" id="legendBar"></div>
      </div>
    </div>

    <div class="heatmap-shell" id="heatmapShell"></div>

    <div class="list-view" id="listView">
      <table>
        <thead>
          <tr>
            <th data-col="ipo_name">IPO Name</th>
            <th data-col="ipo_type">Segment</th>
            <th data-col="status">Status</th>
            <th class="num" data-col="issue_price">Price (₹)</th>
            <th class="num" data-col="issue_size_cr">Size (Cr)</th>
            <th class="num" data-col="total_sub">Sub (×)</th>
            <th class="num" data-col="pred_gmp_pct">Pred GMP</th>
            <th class="num" data-col="market_gmp_pct">Market GMP</th>
            <th class="num" data-col="pred_listing_gain_pct">Listing %</th>
          </tr>
        </thead>
        <tbody id="listTbody"></tbody>
      </table>
    </div>

    <div class="foot-note">
      <span>Click any tile for full IPO breakdown · Hover for quick preview · Use ← / → arrow keys inside detail view</span>
      <span>Real data: <code>amansingh2116/ipo_analysis</code> (2020–2026) · Live quotes: <code>gmptoday.in</code> &amp; <code>ipoji.com</code> · Unofficial GMP estimates, not financial advice.</span>
    </div>
  </div>

  <div class="tooltip" id="tooltip"></div>

  <!-- IPO Detail Modal -->
  <div class="backdrop" id="detailBackdrop" role="dialog" aria-modal="true">
    <div class="modal" id="detailModal"></div>
  </div>

  <!-- Model Stats Modal -->
  <div class="backdrop" id="statsBackdrop" role="dialog" aria-modal="true">
    <div class="modal modal-wide" id="statsModal"></div>
  </div>

  <script id="dashboard-data" type="application/json">__DASHBOARD_JSON__</script>
  <script>
    const DATA = JSON.parse(document.getElementById("dashboard-data").textContent);

    const state = {
      scope: "live",
      sizeMetric: "issue_size_cr",
      colorMetric: "pred_gmp_pct",
      groupBy: "status_type",
      search: "",
      viewMode: "heatmap",
      sortCol: "issue_size_cr",
      sortDir: -1,
      activeId: null,
      renderedItems: []
    };

    const LOGO_PALETTE = [
      "#1d4ed8", "#0f766e", "#7c3aed", "#c2410c", "#be123c",
      "#0369a1", "#4338ca", "#15803d", "#a16207", "#334155"
    ];

    function brandColor(str) {
      let h = 0;
      for (let i = 0; i < str.length; i++) h = (h * 31 + str.charCodeAt(i)) >>> 0;
      return LOGO_PALETTE[h % LOGO_PALETTE.length];
    }

    // Discrete 7-step TradingView-style color ramp
    function getScaleThresholds() {
      if (state.scope === "live" && state.colorMetric === "diff_vs_market_pct") {
        return [-15, -8, -3, 3, 8, 15];
      }
      if (state.scope === "live") {
        return [-15, -5, -1, 1, 5, 15];
      }
      return [-10, -3, -0.5, 0.5, 10, 35];
    }

    const SCALE_COLORS = ["#b22833", "#f23645", "#f77c80", "#c3c8d1", "#4da36f", "#08995a", "#066039"];

    function colorForValue(v) {
      if (v == null || Number.isNaN(v)) return "#c3c8d1";
      const t = getScaleThresholds();
      if (v <= t[0]) return SCALE_COLORS[0];
      if (v <= t[1]) return SCALE_COLORS[1];
      if (v <  t[2]) return SCALE_COLORS[2];
      if (v <= t[3]) return SCALE_COLORS[3];
      if (v <  t[4]) return SCALE_COLORS[4];
      if (v <  t[5]) return SCALE_COLORS[5];
      return SCALE_COLORS[6];
    }

    function renderLegend() {
      const t = getScaleThresholds();
      const labels = [
        `${t[0]}%`, `${t[1]}%`, `${t[2]}%`, "0%", `+${t[4]}%`, `+${t[5]}%`, `>${t[5]}%`
      ];
      if (state.colorMetric === "diff_vs_market_pct") {
        labels[3] = "±" + t[3];
      }
      document.getElementById("legendBar").innerHTML = SCALE_COLORS.map((c, i) =>
        `<span class="legend-step" style="background:${c}">${labels[i]}</span>`
      ).join("");
    }

    function fmtPct(v, d = 2) {
      if (v == null || Number.isNaN(v)) return "—";
      const s = v > 0 ? "+" : "";
      return `${s}${v.toFixed(d)}%`;
    }
    function fmtRs(v, signed = false) {
      if (v == null || Number.isNaN(v)) return "—";
      const sign = signed ? (v > 0 ? "+" : v < 0 ? "−" : "") : (v < 0 ? "−" : "");
      return `${sign}₹${Math.abs(v).toLocaleString("en-IN", { minimumFractionDigits: 1, maximumFractionDigits: 1 })}`;
    }

    function getMetricValue(item, metric) {
      if (item.scope === "hist") {
        if (metric === "pred_gmp_pct") return item.market_gmp_pct;
        if (metric === "pred_listing_gain_pct") return item.actual_listing_gain_pct;
        if (metric === "diff_vs_market_pct") {
          return (item.market_gmp_pct != null && item.actual_listing_gain_pct != null)
            ? +(item.market_gmp_pct - item.actual_listing_gain_pct).toFixed(2)
            : null;
        }
      }
      return item[metric] ?? null;
    }

    function getActiveDataset() {
      let base;
      if (state.scope === "live") base = DATA.live_ipos;
      else if (state.scope === "recent") base = DATA.historical_ipos.filter(d => d.year >= 2025);
      else base = DATA.historical_ipos;

      const q = state.search.trim().toLowerCase();
      return q ? base.filter(d => d.ipo_name.toLowerCase().includes(q) || d.ticker.toLowerCase().includes(q)) : base;
    }

    function getGroupKey(item) {
      if (state.groupBy === "none") return state.scope === "live" ? "Active & Recently Closed" : "Indian IPOs";
      if (state.groupBy === "ipo_type") return item.ipo_type;
      if (state.groupBy === "status") return item.status;
      if (state.groupBy === "year") return String(item.year);
      return `${item.status} · ${item.ipo_type}`;
    }

    function getSizeWeight(item) {
      if (state.sizeMetric === "equal") return 1;
      const raw = state.sizeMetric === "total_sub" ? item.total_sub : item.issue_size_cr;
      if (raw == null || raw <= 0) return 1;
      // Gentle damping on extreme skew so smaller IPOs stay readable like TradingView
      return state.scope === "live" ? Math.pow(raw, 0.42) : Math.pow(raw, 0.55);
    }

    // Squarified treemap layout (Bruls, Huizing, van Wijk)
    function squarify(items, x, y, w, h) {
      const results = [];
      if (!items.length || w <= 0 || h <= 0) return results;
      const total = items.reduce((s, d) => s + d._w, 0);
      if (total <= 0) return results;

      const scaled = items
        .slice()
        .sort((a, b) => b._w - a._w)
        .map(d => ({ data: d, area: (d._w / total) * w * h }));

      function worstRatio(row, shortSide) {
        if (!row.length || shortSide <= 0) return Infinity;
        let sum = 0, maxA = 0, minA = Infinity;
        for (const r of row) {
          sum += r.area;
          if (r.area > maxA) maxA = r.area;
          if (r.area < minA) minA = r.area;
        }
        const s2 = sum * sum;
        const w2 = shortSide * shortSide;
        return Math.max((w2 * maxA) / s2, s2 / (w2 * Math.max(minA, 1e-6)));
      }

      let rx = x, ry = y, rw = w, rh = h;
      let idx = 0;
      while (idx < scaled.length) {
        const row = [];
        const shortSide = Math.min(rw, rh);
        let bestWorst = Infinity;

        while (idx < scaled.length) {
          const next = scaled[idx];
          row.push(next);
          const curWorst = worstRatio(row, shortSide);
          if (row.length === 1 || curWorst <= bestWorst) {
            bestWorst = curWorst;
            idx++;
          } else {
            row.pop();
            break;
          }
        }

        const rowArea = row.reduce((s, r) => s + r.area, 0);
        if (rw >= rh) {
          const colW = rowArea / rh;
          let cy = ry;
          for (const r of row) {
            const tileH = r.area / colW;
            results.push({ data: r.data, x: rx, y: cy, w: colW, h: tileH });
            cy += tileH;
          }
          rx += colW;
          rw -= colW;
        } else {
          const rowH = rowArea / rw;
          let cx = rx;
          for (const r of row) {
            const tileW = r.area / rowH;
            results.push({ data: r.data, x: cx, y: ry, w: tileW, h: rowH });
            cx += tileW;
          }
          ry += rowH;
          rh -= rowH;
        }
      }
      return results;
    }

    function renderHeatmap() {
      const shell = document.getElementById("heatmapShell");
      const items = getActiveDataset();
      state.renderedItems = items;

      if (!items.length) {
        shell.innerHTML = `<div style="padding:48px;text-align:center;color:var(--muted);border:1px solid var(--border);border-radius:8px;">No IPOs match your search.</div>`;
        return;
      }

      const rect = shell.getBoundingClientRect();
      const W = Math.max(rect.width, 320);
      const H = Math.max(Math.min(window.innerHeight - 175, 760), 540);
      shell.style.height = `${H}px`;

      // Group items
      const gmap = new Map();
      for (const it of items) {
        const k = getGroupKey(it);
        if (!gmap.has(k)) gmap.set(k, []);
        gmap.get(k).push({ ...it, _w: getSizeWeight(it) });
      }

      const groups = Array.from(gmap.entries()).map(([key, arr]) => ({
        key,
        items: arr,
        _w: arr.reduce((s, x) => s + x._w, 0)
      }));

      // Order live groups cleanly (Open first)
      if (state.scope === "live") {
        const pref = ["Open · Mainboard", "Open · SME", "Closed · Mainboard", "Closed · SME", "Open", "Closed", "Mainboard", "SME"];
        groups.sort((a, b) => {
          const ia = pref.indexOf(a.key), ib = pref.indexOf(b.key);
          if (ia !== -1 && ib !== -1) return ia - ib;
          return b._w - a._w;
        });
      }

      const groupRects = squarify(groups, 0, 0, W, H);
      const HEADER_H = 22;
      const frag = document.createDocumentFragment();

      for (const gr of groupRects) {
        const pad = 2;
        const gx = gr.x + pad;
        const gy = gr.y + pad;
        const gw = Math.max(0, gr.w - pad * 2);
        const gh = Math.max(0, gr.h - pad * 2);

        const showHeader = state.groupBy !== "none" && gw > 60 && gh > 44;
        if (showHeader) {
          const hdr = document.createElement("div");
          hdr.className = "group-header";
          hdr.style.left = `${gx}px`;
          hdr.style.top = `${gy}px`;
          hdr.style.width = `${gw}px`;
          hdr.style.height = `${HEADER_H}px`;
          hdr.innerHTML = `${gr.data.key} <span class="chev">›</span><span class="gcount">${gr.data.items.length}</span>`;
          frag.appendChild(hdr);
        }

        const innerY = showHeader ? gy + HEADER_H : gy;
        const innerH = showHeader ? Math.max(0, gh - HEADER_H) : gh;
        const tiles = squarify(gr.data.items, gx, innerY, gw, innerH);

        for (const t of tiles) {
          const item = t.data;
          const val = getMetricValue(item, state.colorMetric);
          const bg = colorForValue(val);
          const el = document.createElement("div");
          el.className = "tile";
          el.style.left = `${t.x}px`;
          el.style.top = `${t.y}px`;
          el.style.width = `${t.w}px`;
          el.style.height = `${t.h}px`;
          el.style.background = bg;
          el.dataset.id = item.id;

          const minDim = Math.min(t.w, t.h);
          if (minDim >= 96) {
            const badgeSize = Math.round(Math.min(Math.max(minDim * 0.25, 28), 54));
            const tickSize = Math.round(Math.min(Math.max(minDim * 0.145, 13), 24));
            const pctSize = Math.round(Math.min(Math.max(minDim * 0.105, 11), 17));
            const subSize = Math.round(Math.max(pctSize - 2, 10));
            const badgeColor = brandColor(item.ipo_name);
            const extra = item.total_sub != null ? `${item.total_sub.toFixed(item.total_sub >= 100 ? 0 : 1)}×` : "";
            el.innerHTML = `
              ${item.scope === "live" && minDim >= 120 ? `<span class="tile-tag">${item.status}</span>` : ""}
              <div class="tile-badge" style="width:${badgeSize}px;height:${badgeSize}px;font-size:${Math.round(badgeSize * 0.4)}px;color:${badgeColor};margin-bottom:5px;">${item.initials}</div>
              <div class="tile-ticker" style="font-size:${tickSize}px;">${item.ticker}</div>
              <div class="tile-pct" style="font-size:${pctSize}px;margin-top:2px;">${fmtPct(val)}</div>
              ${minDim >= 135 && extra ? `<div class="tile-sub" style="font-size:${subSize}px;margin-top:2px;">Sub ${extra} · ₹${Math.round(item.issue_price)}</div>` : ""}
            `;
          } else if (minDim >= 52) {
            const tickSize = Math.round(Math.min(Math.max(minDim * 0.2, 10), 14));
            const pctSize = Math.round(Math.max(tickSize - 2, 9));
            el.innerHTML = `
              <div class="tile-ticker" style="font-size:${tickSize}px;">${item.ticker}</div>
              <div class="tile-pct" style="font-size:${pctSize}px;margin-top:1px;">${fmtPct(val, 1)}</div>
            `;
          } else if (minDim >= 28 && t.w >= 34) {
            el.innerHTML = `<div class="tile-ticker" style="font-size:9px;">${item.ticker.slice(0, 4)}</div>`;
          }

          el.addEventListener("mouseenter", (e) => showTooltip(e, item));
          el.addEventListener("mousemove", moveTooltip);
          el.addEventListener("mouseleave", hideTooltip);
          el.addEventListener("click", () => openDetail(item.id));
          frag.appendChild(el);
        }
      }

      shell.innerHTML = "";
      shell.appendChild(frag);
    }

    function renderListView() {
      const items = getActiveDataset().slice().sort((a, b) => {
        const col = state.sortCol;
        const va = col === "pred_gmp_pct" || col === "pred_listing_gain_pct" ? getMetricValue(a, col) : a[col];
        const vb = col === "pred_gmp_pct" || col === "pred_listing_gain_pct" ? getMetricValue(b, col) : b[col];
        if (va == null && vb == null) return 0;
        if (va == null) return 1;
        if (vb == null) return -1;
        if (typeof va === "string") return va.localeCompare(vb) * state.sortDir;
        return (va - vb) * state.sortDir;
      });
      state.renderedItems = items;

      document.getElementById("listTbody").innerHTML = items.map(it => {
        const pVal = getMetricValue(it, "pred_gmp_pct");
        const mVal = it.market_gmp_pct;
        const lVal = getMetricValue(it, "pred_listing_gain_pct");
        return `
          <tr data-id="${it.id}">
            <td><strong>${it.ipo_name}</strong></td>
            <td><span class="tag">${it.ipo_type}</span></td>
            <td><span class="tag ${it.status === "Open" ? "tag-open" : (it.status === "Closed" ? "tag-closed" : "")}">${it.status}</span></td>
            <td class="num">${it.issue_price != null ? it.issue_price.toFixed(0) : "—"}</td>
            <td class="num">${it.issue_size_cr != null ? it.issue_size_cr.toLocaleString("en-IN", { maximumFractionDigits: 1 }) : "—"}</td>
            <td class="num">${it.total_sub != null ? it.total_sub.toFixed(2) + "×" : "—"}</td>
            <td class="num"><span class="pill-val" style="background:${colorForValue(pVal)}">${fmtPct(pVal, 1)}</span></td>
            <td class="num"><span class="pill-val" style="background:${colorForValue(mVal)}">${fmtPct(mVal, 1)}</span></td>
            <td class="num"><span class="pill-val" style="background:${colorForValue(lVal)}">${fmtPct(lVal, 1)}</span></td>
          </tr>
        `;
      }).join("");

      document.querySelectorAll("#listTbody tr").forEach(tr => {
        tr.addEventListener("click", () => openDetail(tr.dataset.id));
      });
    }

    function showTooltip(e, item) {
      const tt = document.getElementById("tooltip");
      const val = getMetricValue(item, state.colorMetric);
      const isLive = item.scope === "live";
      tt.innerHTML = `
        <div class="tt-head">
          <span class="tt-dot" style="background:${colorForValue(val)}"></span>
          <div>
            <div class="tt-name">${item.ipo_name}</div>
            <div class="tt-sub">${item.ipo_type} · ${item.status}${item.listing_date ? " · " + item.listing_date : ""}</div>
          </div>
        </div>
        <div class="tt-row"><span>Issue Price</span><span>${fmtRs(item.issue_price)}</span></div>
        <div class="tt-row"><span>Issue Size</span><span>₹${item.issue_size_cr} Cr</span></div>
        <div class="tt-row"><span>Subscription</span><span>${item.total_sub != null ? item.total_sub + "×" : "—"}</span></div>
        ${isLive ? `<div class="tt-row"><span>Pred GMP</span><span style="color:${colorForValue(item.pred_gmp_pct)}">${fmtPct(item.pred_gmp_pct)} (${fmtRs(item.pred_gmp_rs, true)})</span></div>` : ""}
        <div class="tt-row"><span>${isLive ? "Live Market GMP" : "Final GMP"}</span><span style="color:${colorForValue(item.market_gmp_pct)}">${fmtPct(item.market_gmp_pct)} (${fmtRs(item.market_gmp_rs, true)})</span></div>
        <div class="tt-row"><span>${isLive ? "Pred Listing" : "Actual Listing"}</span><span>${fmtPct(getMetricValue(item, "pred_listing_gain_pct"))}</span></div>
      `;
      tt.style.display = "block";
      moveTooltip(e);
    }

    function moveTooltip(e) {
      const tt = document.getElementById("tooltip");
      const x = e.clientX + 14;
      const y = e.clientY + 14;
      const maxX = window.innerWidth - tt.offsetWidth - 12;
      const maxY = window.innerHeight - tt.offsetHeight - 12;
      tt.style.left = `${Math.max(8, Math.min(x, maxX))}px`;
      tt.style.top = `${Math.max(8, Math.min(y, maxY))}px`;
    }

    function hideTooltip() {
      document.getElementById("tooltip").style.display = "none";
    }

    function buildRangeSvg(item) {
      if (!item.pred_range_pct) return "";
      let lo = item.pred_range_pct[0], hi = item.pred_range_pct[1];
      if (item.market_gmp_pct != null) { lo = Math.min(lo, item.market_gmp_pct); hi = Math.max(hi, item.market_gmp_pct); }
      if (item.tracker_pct_range) { lo = Math.min(lo, item.tracker_pct_range[0]); hi = Math.max(hi, item.tracker_pct_range[1]); }
      lo = Math.floor((lo - 8) / 10) * 10;
      hi = Math.ceil((hi + 8) / 10) * 10;
      const W = 700, H = 76, padL = 24, padR = 24;
      const x = (v) => padL + ((v - lo) / (hi - lo || 1)) * (W - padL - padR);
      const x0 = x(0);

      let svg = `<defs><linearGradient id="tvGrad" x1="0%" y1="0%" x2="100%" y2="0%">
        <stop offset="0%" stop-color="#f23645"/><stop offset="${Math.max(0, Math.min(100, ((0 - lo) / (hi - lo)) * 100))}%" stop-color="#c3c8d1"/><stop offset="100%" stop-color="#08995a"/>
      </linearGradient></defs>`;
      svg += `<rect x="${padL}" y="30" width="${W - padL - padR}" height="8" rx="4" fill="url(#tvGrad)" opacity="0.35"/>`;
      svg += `<line x1="${x0}" y1="22" x2="${x0}" y2="46" stroke="#6a6d78" stroke-width="1.5" stroke-dasharray="3 2"/>`;
      svg += `<text x="${x0}" y="60" text-anchor="middle" fill="#6a6d78" font-size="10.5">0%</text>`;

      // 80% empirical range bar
      svg += `<rect x="${x(item.pred_range_pct[0])}" y="27" width="${Math.max(2, x(item.pred_range_pct[1]) - x(item.pred_range_pct[0]))}" height="14" rx="3" fill="#2962ff" opacity="0.22" stroke="#2962ff" stroke-width="1.2"/>`;

      // Tracker spread bar
      if (item.tracker_pct_range) {
        svg += `<rect x="${x(item.tracker_pct_range[0])}" y="32" width="${Math.max(2, x(item.tracker_pct_range[1]) - x(item.tracker_pct_range[0]))}" height="4" rx="2" fill="#08995a" opacity="0.75"/>`;
      }

      // Pred point
      const px = x(item.pred_gmp_pct);
      svg += `<circle cx="${px}" cy="34" r="6" fill="#2962ff" stroke="#fff" stroke-width="2"/>`;
      svg += `<text x="${px}" y="18" text-anchor="middle" fill="#2962ff" font-size="11" font-weight="700">Pred ${fmtPct(item.pred_gmp_pct, 1)}</text>`;

      // Market point
      if (item.market_gmp_pct != null) {
        const mx = x(item.market_gmp_pct);
        svg += `<rect x="${mx - 5}" y="29" width="10" height="10" transform="rotate(45 ${mx} 34)" fill="#08995a" stroke="#fff" stroke-width="1.8"/>`;
        svg += `<text x="${mx}" y="68" text-anchor="middle" fill="#066039" font-size="11" font-weight="700">Mkt ${fmtPct(item.market_gmp_pct, 1)}</text>`;
      }

      svg += `<text x="${padL}" y="60" text-anchor="start" fill="#6a6d78" font-size="10">${lo}%</text>`;
      svg += `<text x="${W - padR}" y="60" text-anchor="end" fill="#6a6d78" font-size="10">+${hi}%</text>`;

      return `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;border:1px solid var(--border);border-radius:6px;background:var(--surface-alt);">${svg}</svg>`;
    }

    function openDetail(id) {
      const item = state.renderedItems.find(d => d.id === id)
        || DATA.live_ipos.find(d => d.id === id)
        || DATA.historical_ipos.find(d => d.id === id);
      if (!item) return;
      state.activeId = item.id;
      hideTooltip();

      const isLive = item.scope === "live";
      const mainVal = getMetricValue(item, isLive ? "pred_gmp_pct" : "market_gmp_pct");
      const heroBg = colorForValue(mainVal);
      const bkt = DATA.sub_buckets.find(b => b.bucket === item.sub_bucket);

      const subMax = Math.max(item.qib_sub || 0, item.nii_sub || 0, item.retail_sub || 0, item.total_sub || 0, 1);
      const subBar = (label, v, color) => {
        if (v == null) return "";
        const w = Math.max(2, Math.min(100, (v / subMax) * 100));
        return `<div class="sub-bar-row"><strong>${label}</strong><div class="sub-bar-track"><div class="sub-bar-fill" style="width:${w}%;background:${color}"></div></div><span style="text-align:right;font-weight:700;">${v.toFixed(2)}×</span></div>`;
      };

      const modal = document.getElementById("detailModal");
      modal.innerHTML = `
        <div class="modal-top">
          <div class="modal-identity">
            <div class="modal-logo" style="background:${brandColor(item.ipo_name)}">${item.initials}</div>
            <div style="min-width:0;">
              <h2 class="modal-title">${item.ipo_name}</h2>
              <div class="modal-tags">
                <span class="tag">${item.ticker}</span>
                <span class="tag">${item.ipo_type}</span>
                <span class="tag ${item.status === "Open" ? "tag-open" : (item.status === "Closed" ? "tag-closed" : "")}">${item.status}</span>
                ${item.listing_date ? `<span class="tag">Listed ${item.listing_date}</span>` : ""}
              </div>
            </div>
          </div>
          <div class="modal-nav">
            <button class="icon-btn" id="prevIpoBtn" title="Previous IPO (←)">‹</button>
            <button class="icon-btn" id="nextIpoBtn" title="Next IPO (→)">›</button>
            <button class="icon-btn" id="closeDetailBtn" title="Close (Esc)">✕</button>
          </div>
        </div>

        <div class="hero-strip">
          <div class="hero-cell colored" style="background:${heroBg}">
            <div class="hero-k">${isLive ? "Predicted GMP" : "Final Recorded GMP"}</div>
            <div class="hero-v">${fmtPct(mainVal)}</div>
            <div class="hero-sub">${isLive ? fmtRs(item.pred_gmp_rs, true) : fmtRs(item.market_gmp_rs, true)} per share</div>
          </div>
          ${isLive ? `
          <div class="hero-cell colored" style="background:${colorForValue(item.market_gmp_pct)}">
            <div class="hero-k">Live Market GMP</div>
            <div class="hero-v">${fmtPct(item.market_gmp_pct)}</div>
            <div class="hero-sub">${fmtRs(item.market_gmp_rs, true)}${item.tracker_count ? ` · ${item.tracker_count} trackers` : ""}</div>
          </div>` : ""}
          <div class="hero-cell">
            <div class="hero-k">${isLive ? "Est. Listing Gain" : "Actual Listing Gain"}</div>
            <div class="hero-v" style="color:${colorForValue(isLive ? item.pred_listing_gain_pct : item.actual_listing_gain_pct)}">${fmtPct(isLive ? item.pred_listing_gain_pct : item.actual_listing_gain_pct)}</div>
            <div class="hero-sub">Est. price ${fmtRs(item.est_listing_price_rs)}</div>
          </div>
          <div class="hero-cell">
            <div class="hero-k">Subscription</div>
            <div class="hero-v">${item.total_sub != null ? item.total_sub.toFixed(2) + "×" : "—"}</div>
            <div class="hero-sub">${isLive && item.sub_source ? "Source: " + item.sub_source : "Final subscription"}</div>
          </div>
        </div>

        <div class="modal-body">
          ${isLive ? `
          <div class="section-block">
            <h3 class="sec-title">Prediction vs Live Market Position</h3>
            ${buildRangeSvg(item)}
            <div style="display:flex;justify-content:space-between;font-size:11.5px;color:var(--muted);margin-top:6px;flex-wrap:wrap;gap:6px;">
              <span>80% empirical range: <strong>${item.pred_range_pct ? `${fmtPct(item.pred_range_pct[0], 1)} to ${fmtPct(item.pred_range_pct[1], 1)}` : "—"}</strong> (${item.pred_range_rs ? `${fmtRs(item.pred_range_rs[0], true)} to ${fmtRs(item.pred_range_rs[1], true)}` : "—"})</span>
              ${item.tracker_range ? `<span>Tracker spread: <strong>${item.tracker_range}</strong></span>` : ""}
            </div>
          </div>` : ""}

          <div class="section-block">
            <h3 class="sec-title">Issue Fundamentals &amp; Pricing</h3>
            <div class="detail-grid">
              <div class="dg-cell"><div class="dg-k">${isLive ? "Price Band" : "Issue Price"}</div><div class="dg-v">${isLive ? (item.price_band || fmtRs(item.issue_price)) : fmtRs(item.issue_price)}</div></div>
              <div class="dg-cell"><div class="dg-k">Issue Size</div><div class="dg-v">₹${item.issue_size_cr} Cr</div></div>
              <div class="dg-cell"><div class="dg-k">Segment</div><div class="dg-v">${item.ipo_type}</div></div>
              ${isLive ? `<div class="dg-cell"><div class="dg-k">P/E Ratio</div><div class="dg-v">${item.pe_ratio != null ? item.pe_ratio + "×" : "—"}</div></div>` : `<div class="dg-cell"><div class="dg-k">Listing Date</div><div class="dg-v">${item.listing_date}</div></div>`}
              ${isLive ? `<div class="dg-cell"><div class="dg-k">Model − Market</div><div class="dg-v" style="color:${colorForValue(item.diff_vs_market_pct)}">${item.diff_vs_market_pct != null ? (item.diff_vs_market_pct > 0 ? "+" : "") + item.diff_vs_market_pct.toFixed(1) + " pts" : "—"}</div></div>` : `<div class="dg-cell"><div class="dg-k">GMP − Actual</div><div class="dg-v">${item.actual_listing_gain_pct != null ? (item.market_gmp_pct - item.actual_listing_gain_pct).toFixed(1) + " pts" : "—"}</div></div>`}
              <div class="dg-cell"><div class="dg-k">Est. Listing Price</div><div class="dg-v">${fmtRs(item.est_listing_price_rs)}</div></div>
            </div>
          </div>

          ${isLive && (item.qib_sub != null || item.nii_sub != null || item.retail_sub != null) ? `
          <div class="section-block">
            <h3 class="sec-title">Subscription Breakdown</h3>
            <div class="sub-bars">
              ${subBar("QIB", item.qib_sub, "#066039")}
              ${subBar("NII / HNI", item.nii_sub, "#08995a")}
              ${subBar("Retail", item.retail_sub, "#4da36f")}
              ${subBar("Total", item.total_sub, "#2962ff")}
            </div>
          </div>` : ""}

          ${bkt ? `
          <div class="section-block">
            <h3 class="sec-title">Historical Context (2020–2026 Peer Bucket)</h3>
            <div class="ctx-banner" style="border-left-color:${colorForValue(bkt.med_gmp)}">
              Across <strong>${bkt.count}</strong> historical Indian IPOs in the <strong>${bkt.bucket}</strong> subscription bucket,
              median final GMP was <strong>${fmtPct(bkt.med_gmp, 1)}</strong> and median actual opening listing gain was
              <strong>${fmtPct(bkt.med_list, 1)}</strong>.
              ${item.status === "Open" ? `<br/><span style="color:#9a5700;font-weight:600;">Note: Bidding is still open — final Day-3 subscription is often much higher than mid-issue readings.</span>` : ""}
            </div>
          </div>` : ""}

          ${isLive && item.url ? `<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;"><span style="font-size:11.5px;color:var(--muted);">Unofficial grey market quote — informational only.</span><a class="ext-link" href="${item.url}" target="_blank" rel="noopener noreferrer">View full prospectus &amp; dates on gmptoday.in ↗</a></div>` : ""}
        </div>
      `;

      document.getElementById("detailBackdrop").classList.add("open");
      document.getElementById("closeDetailBtn").onclick = closeDetail;
      document.getElementById("prevIpoBtn").onclick = () => stepDetail(-1);
      document.getElementById("nextIpoBtn").onclick = () => stepDetail(1);
    }

    function stepDetail(dir) {
      const list = state.renderedItems;
      if (!list.length) return;
      const idx = list.findIndex(d => d.id === state.activeId);
      const nextIdx = (idx + dir + list.length) % list.length;
      openDetail(list[nextIdx].id);
    }

    function closeDetail() {
      document.getElementById("detailBackdrop").classList.remove("open");
      state.activeId = null;
    }

    function buildBarChartSvg(items, keys, colors, labelsFmt) {
      const W = 400, H = 220, padL = 38, padR = 12, padT = 18, padB = 40;
      const iW = W - padL - padR, iH = H - padT - padB;
      const maxV = Math.max(...items.flatMap(d => keys.map(k => d[k] || 0)), 10) * 1.15;
      const y = (v) => padT + iH - (v / maxV) * iH;
      const step = maxV > 120 ? 100 : (maxV > 50 ? 15 : 10);
      let svg = "";
      for (let t = 0; t <= maxV; t += step) {
        svg += `<line x1="${padL}" y1="${y(t)}" x2="${W - padR}" y2="${y(t)}" stroke="#e0e3eb" stroke-dasharray="3 2"/>`;
        svg += `<text x="${padL - 6}" y="${y(t) + 3}" text-anchor="end" fill="#6a6d78" font-size="9.5">${labelsFmt(t)}</text>`;
      }
      const slot = iW / items.length;
      const bw = slot * 0.34;
      items.forEach((d, i) => {
        const gx = padL + i * slot + slot * 0.14;
        if (keys.length === 2 && colors.stacked) {
          const total = d[keys[0]] + d[keys[1]];
          svg += `<rect x="${gx + 4}" y="${y(d[keys[0]])}" width="${bw * 1.6}" height="${Math.max(1, y(0) - y(d[keys[0]]))}" fill="${colors.c[0]}"/>`;
          svg += `<rect x="${gx + 4}" y="${y(total)}" width="${bw * 1.6}" height="${Math.max(0, y(d[keys[0]]) - y(total))}" fill="${colors.c[1]}"/>`;
          svg += `<text x="${gx + 4 + bw * 0.8}" y="${y(total) - 4}" text-anchor="middle" fill="#131722" font-size="9" font-weight="700">${total}</text>`;
        } else {
          keys.forEach((k, ki) => {
            svg += `<rect x="${gx + ki * (bw + 2)}" y="${y(d[k])}" width="${bw}" height="${Math.max(1, y(0) - y(d[k]))}" fill="${colors.c[ki]}"/>`;
          });
        }
        svg += `<text x="${padL + i * slot + slot / 2}" y="${H - 22}" text-anchor="middle" fill="#131722" font-size="9.5" font-weight="700">${d.bucket || d.year}</text>`;
        svg += `<text x="${padL + i * slot + slot / 2}" y="${H - 9}" text-anchor="middle" fill="#6a6d78" font-size="8.5">${d.count !== undefined && d.bucket ? "n=" + d.count : "med " + d.med_gmp + "%"}</text>`;
      });
      return `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">${svg}</svg>`;
    }

    function openStats() {
      const m = DATA.model_summary;
      const c = DATA.calibration;
      document.getElementById("statsModal").innerHTML = `
        <div class="modal-top">
          <div>
            <h2 class="modal-title">Model Benchmark &amp; Historical Calibration</h2>
            <div class="top-meta">Trained on ${m.n_samples.toLocaleString("en-IN")} real Indian IPOs (${m.n_mainboard} Mainboard, ${m.n_sme} SME | ${m.date_min} to ${m.date_max})</div>
          </div>
          <button class="icon-btn" id="closeStatsBtn">✕</button>
        </div>
        <div class="hero-strip">
          <div class="hero-cell colored" style="background:#08995a">
            <div class="hero-k">Best GMP Model</div>
            <div class="hero-v">${m.best_model}</div>
            <div class="hero-sub">MAE ${m.gmp_metrics[0].mae_pct}% · R² ${m.gmp_metrics[0].r2}</div>
          </div>
          <div class="hero-cell">
            <div class="hero-k">Direction Accuracy</div>
            <div class="hero-v">${m.gmp_metrics[0].direction_acc_pct}%</div>
            <div class="hero-sub">TimeSeriesSplit(5) CV</div>
          </div>
          <div class="hero-cell">
            <div class="hero-k">Mainboard vs SME MAE</div>
            <div class="hero-v">${m.segment_mae.Mainboard}%</div>
            <div class="hero-sub">SME MAE: ${m.segment_mae.SME}%</div>
          </div>
          <div class="hero-cell">
            <div class="hero-k">GMP → Listing Match</div>
            <div class="hero-v">${c.gmp_dir_match_pct}%</div>
            <div class="hero-sub">Overest ${c.gmp_overest_pct}% · bias +${c.gmp_median_bias_pct}%</div>
          </div>
        </div>
        <div class="modal-body">
          <div class="section-block">
            <div class="stats-grid">
              <div class="stats-card">
                <h3>Subscription Bucket vs Median GMP &amp; Listing (%)</h3>
                ${buildBarChartSvg(DATA.sub_buckets, ["med_gmp", "med_list"], { c: ["#2962ff", "#08995a"], stacked: false }, v => v + "%")}
              </div>
              <div class="stats-card">
                <h3>Historical IPOs by Year (Mainboard + SME)</h3>
                ${buildBarChartSvg(DATA.yearly, ["mainboard", "sme"], { c: ["#2962ff", "#08995a"], stacked: true }, v => v)}
              </div>
            </div>
          </div>
          <div class="section-block">
            <h3 class="sec-title">Cross-Validation Model Comparison (Lower MAE is Better)</h3>
            <table class="mini-table">
              <thead><tr><th>Model</th><th class="num">MAE (%)</th><th class="num">RMSE (%)</th><th class="num">R²</th><th class="num">Dir Acc</th></tr></thead>
              <tbody>
                ${m.gmp_metrics.map(r => `<tr><td><strong>${r.model}</strong>${r.model === m.best_model ? ` <span class="tag tag-closed" style="margin-left:6px;">Selected</span>` : ""}</td><td class="num">${r.mae_pct.toFixed(2)}%</td><td class="num">${r.rmse_pct.toFixed(2)}%</td><td class="num">${r.r2.toFixed(3)}</td><td class="num">${r.direction_acc_pct.toFixed(1)}%</td></tr>`).join("")}
              </tbody>
            </table>
          </div>
        </div>
      `;
      document.getElementById("statsBackdrop").classList.add("open");
      document.getElementById("closeStatsBtn").onclick = () => document.getElementById("statsBackdrop").classList.remove("open");
    }

    function renderAll() {
      const m = DATA.model_summary;
      document.getElementById("topMeta").textContent =
        `Model: ${m.best_model} (${m.gmp_metrics[0].mae_pct}% MAE, ${m.gmp_metrics[0].direction_acc_pct}% dir acc) · Updated ${DATA.generated_at}`;
      renderLegend();

      const hm = document.getElementById("heatmapShell");
      const lv = document.getElementById("listView");
      if (state.viewMode === "heatmap") {
        hm.style.display = "block";
        lv.style.display = "none";
        renderHeatmap();
      } else {
        hm.style.display = "none";
        lv.style.display = "block";
        renderListView();
      }
    }

    // Bind controls
    document.getElementById("scopeSel").addEventListener("change", (e) => {
      state.scope = e.target.value;
      if (state.scope !== "live") {
        if (state.groupBy === "status_type" || state.groupBy === "status") state.groupBy = "year";
        document.getElementById("groupSel").value = state.groupBy;
        if (state.colorMetric === "pred_gmp_pct") {
          state.colorMetric = "market_gmp_pct";
          document.getElementById("colorSel").value = "market_gmp_pct";
        }
      } else {
        state.groupBy = "status_type";
        document.getElementById("groupSel").value = "status_type";
        state.colorMetric = "pred_gmp_pct";
        document.getElementById("colorSel").value = "pred_gmp_pct";
      }
      renderAll();
    });
    document.getElementById("sizeSel").addEventListener("change", (e) => { state.sizeMetric = e.target.value; renderAll(); });
    document.getElementById("colorSel").addEventListener("change", (e) => { state.colorMetric = e.target.value; renderAll(); });
    document.getElementById("groupSel").addEventListener("change", (e) => { state.groupBy = e.target.value; renderAll(); });
    document.getElementById("searchInput").addEventListener("input", (e) => { state.search = e.target.value; renderAll(); });
    document.getElementById("viewToggleBtn").addEventListener("click", (e) => {
      state.viewMode = state.viewMode === "heatmap" ? "table" : "heatmap";
      e.target.textContent = state.viewMode === "heatmap" ? "Table" : "Heatmap";
      e.target.classList.toggle("active", state.viewMode === "table");
      renderAll();
    });
    document.getElementById("statsBtn").addEventListener("click", openStats);

    document.querySelectorAll("#listView thead th").forEach(th => {
      th.addEventListener("click", () => {
        const col = th.dataset.col;
        if (state.sortCol === col) state.sortDir *= -1;
        else { state.sortCol = col; state.sortDir = -1; }
        renderListView();
      });
    });

    document.getElementById("detailBackdrop").addEventListener("click", (e) => {
      if (e.target.id === "detailBackdrop") closeDetail();
    });
    document.getElementById("statsBackdrop").addEventListener("click", (e) => {
      if (e.target.id === "statsBackdrop") e.target.classList.remove("open");
    });

    window.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        closeDetail();
        document.getElementById("statsBackdrop").classList.remove("open");
      } else if (state.activeId && e.key === "ArrowRight") {
        stepDetail(1);
      } else if (state.activeId && e.key === "ArrowLeft") {
        stepDetail(-1);
      }
    });

    let resizeTimer;
    window.addEventListener("resize", () => {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(() => { if (state.viewMode === "heatmap") renderHeatmap(); }, 90);
    });

    renderAll();
  </script>
</body>
</html>
"""


def generate_html(
    pred_csv: Path = DEFAULT_PRED_CSV,
    cache_csv: Path = DEFAULT_CACHE_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    out_html: Path = DEFAULT_OUT_HTML,
) -> Path:
    payload = build_payload(pred_csv, cache_csv, model_path)
    safe_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    html_text = HTML_TEMPLATE.replace("__DASHBOARD_JSON__", safe_json)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html_text, encoding="utf-8")
    return out_html


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build TradingView-style HTML heatmap for Indian IPO GMP stats.")
    parser.add_argument("--pred-csv", type=Path, default=DEFAULT_PRED_CSV)
    parser.add_argument("--history-csv", type=Path, default=DEFAULT_CACHE_PATH)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_HTML)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    out_path = generate_html(args.pred_csv, args.history_csv, args.model, args.out)
    print(f"Generated TradingView-style heatmap HTML: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
