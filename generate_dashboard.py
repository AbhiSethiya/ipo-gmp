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
      --bg: #f2f2f7;
      --surface: #ffffff;
      --surface-alt: #ffffff;
      --sheet-bg: #f2f2f7;
      --border: rgba(60, 60, 67, 0.12);
      --border-strong: rgba(60, 60, 67, 0.22);
      --text: #1c1c1e;
      --muted: #6c6c70;
      --chip-bg: #e5e5ea;
      --apple-blue: #007aff;
      --r3: #a8202c;
      --r2: #d93644;
      --r1: #e3727b;
      --n0: #8e8e93;
      --g1: #4ba670;
      --g2: #248a3d;
      --g3: #15612b;
      --ease-spring: cubic-bezier(0.22, 1, 0.36, 1);
    }

    * { box-sizing: border-box; }
    html, body {
      margin: 0;
      padding: 0;
      background: var(--bg);
      color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", "Helvetica Neue", Arial, sans-serif;
      font-size: 14px;
      line-height: 1.45;
      letter-spacing: 0;
      font-optical-sizing: auto;
      font-variant-numeric: tabular-nums;
      -webkit-font-smoothing: antialiased;
      -moz-osx-font-smoothing: grayscale;
    }

    .app {
      display: flex;
      flex-direction: column;
      min-height: 100vh;
      max-width: 1480px;
      margin: 0 auto;
      padding: 22px 24px 26px;
    }

    /* Title */
    .top-title-row {
      display: flex;
      align-items: baseline;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 14px;
      padding: 0 2px;
      flex-wrap: wrap;
    }
    .top-title-row h1 {
      margin: 0;
      font-size: 32px;
      line-height: 1.06;
      font-weight: 700;
      letter-spacing: -0.028em;
      font-optical-sizing: auto;
      color: var(--text);
    }
    .top-meta {
      font-size: 12.5px;
      font-weight: 500;
      color: var(--muted);
      letter-spacing: -0.005em;
    }

    /* Apple Frosted-Glass Toolbar */
    .toolbar {
      position: sticky;
      top: 10px;
      z-index: 40;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      padding: 8px 12px;
      border: 1px solid var(--border);
      border-top: 1px solid rgba(255, 255, 255, 0.78);
      border-radius: 14px;
      background: rgba(255, 255, 255, 0.68);
      backdrop-filter: saturate(180%) blur(22px);
      -webkit-backdrop-filter: saturate(180%) blur(22px);
      box-shadow: 0 6px 24px rgba(0, 0, 0, 0.055), inset 0 1px 0 rgba(255, 255, 255, 0.7);
      margin-bottom: 14px;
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
      border-radius: 9px;
      padding: 5px 9px;
      font-size: 13px;
      color: var(--text);
      background: transparent;
      cursor: pointer;
      transition: background 0.18s var(--ease-spring);
    }
    .tb-select-wrap:hover { background: rgba(0, 0, 0, 0.05); }
    .tb-select-wrap svg { width: 14px; height: 14px; stroke: var(--muted); flex-shrink: 0; }
    .tb-select-wrap select {
      border: none;
      background: transparent;
      color: var(--text);
      font-family: inherit;
      font-size: 13px;
      font-weight: 600;
      letter-spacing: -0.01em;
      cursor: pointer;
      outline: none;
      padding-right: 4px;
    }

    .tb-sep {
      width: 1px;
      height: 18px;
      background: var(--border);
      margin: 0 2px;
    }

    .tb-search {
      border: 1px solid transparent;
      border-radius: 9px;
      padding: 6px 11px;
      font-size: 12.5px;
      color: var(--text);
      background: rgba(118, 118, 128, 0.12);
      width: 162px;
      outline: none;
      font-family: inherit;
      transition: background 0.18s ease, box-shadow 0.18s ease, width 0.22s var(--ease-spring);
    }
    .tb-search::placeholder { color: var(--muted); }
    .tb-search:focus {
      background: #ffffff;
      border-color: rgba(0, 122, 255, 0.55);
      box-shadow: 0 0 0 3px rgba(0, 122, 255, 0.18);
      width: 192px;
    }

    /* Apple Segmented Control with sliding spring pill */
    .seg-control {
      position: relative;
      display: inline-flex;
      background: rgba(118, 118, 128, 0.12);
      border-radius: 9px;
      padding: 2px;
      gap: 0;
    }
    .seg-indicator {
      position: absolute;
      top: 2px;
      bottom: 2px;
      left: 2px;
      border-radius: 7px;
      background: #ffffff;
      box-shadow: 0 1px 4px rgba(0, 0, 0, 0.13), 0 0 1px rgba(0, 0, 0, 0.08);
      pointer-events: none;
      z-index: 0;
    }
    .seg-btn {
      position: relative;
      z-index: 1;
      border: none;
      background: transparent;
      color: var(--muted);
      font-family: inherit;
      font-size: 12px;
      font-weight: 600;
      letter-spacing: 0.005em;
      padding: 5px 12px;
      border-radius: 7px;
      cursor: pointer;
      transition: color 0.15s ease, transform 100ms ease-out;
    }
    .seg-btn:active { transform: scale(0.96); }
    .seg-btn.active {
      color: var(--text);
    }

    .tb-btn {
      display: inline-flex;
      align-items: center;
      gap: 5px;
      border: 1px solid var(--border);
      background: #ffffff;
      color: var(--text);
      border-radius: 9px;
      padding: 5px 11px;
      font-size: 12px;
      font-weight: 600;
      letter-spacing: -0.01em;
      cursor: pointer;
      font-family: inherit;
      box-shadow: 0 1px 2px rgba(0, 0, 0, 0.04);
      transition: all 0.18s var(--ease-spring);
    }
    .tb-btn:hover { background: var(--chip-bg); }
    .tb-btn:active { transform: scale(0.96); transition: transform 100ms ease-out; }
    .tb-btn.active {
      background: var(--text);
      color: #fff;
      border-color: var(--text);
    }

    /* Discrete Legend */
    .legend-bar {
      display: inline-flex;
      align-items: stretch;
      border-radius: 7px;
      overflow: hidden;
      font-size: 10px;
      font-weight: 600;
      color: #ffffff;
      box-shadow: inset 0 0 0 1px rgba(0, 0, 0, 0.05);
    }
    .legend-step {
      padding: 5px 7px;
      min-width: 38px;
      text-align: center;
      line-height: 1;
    }

    /* Heatmap Canvas Card */
    .heatmap-shell {
      position: relative;
      width: 100%;
      flex: 1 1 auto;
      min-height: 580px;
      background: #ffffff;
      border: 1px solid var(--border);
      border-radius: 18px;
      box-shadow: 0 12px 34px rgba(0, 0, 0, 0.05);
      overflow: hidden;
    }

    .group-header {
      position: absolute;
      display: flex;
      align-items: center;
      gap: 4px;
      padding: 0 8px;
      font-size: 11.5px;
      font-weight: 600;
      letter-spacing: -0.01em;
      color: var(--text);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
      background: #ffffff;
      user-select: none;
    }
    .group-header .chev { color: var(--muted); font-weight: 400; font-size: 13px; }
    .group-header .gcount { color: var(--muted); font-weight: 500; font-size: 11px; margin-left: 2px; }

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
      padding: 4px;
      border: 2.5px solid #ffffff;
      border-radius: 10px;
      transition: filter 110ms ease-out;
      user-select: none;
    }
    .tile:hover {
      filter: brightness(0.91);
      outline: 2px solid rgba(255, 255, 255, 0.92);
      outline-offset: -3.5px;
      z-index: 25;
    }
    .tile:active {
      filter: brightness(0.84);
      transition: filter 60ms ease-out;
    }

    .tile-badge {
      display: flex;
      align-items: center;
      justify-content: center;
      border-radius: 50%;
      background: rgba(255, 255, 255, 0.96);
      color: var(--text);
      font-weight: 700;
      letter-spacing: -0.025em;
      box-shadow: 0 1px 3px rgba(0, 0, 0, 0.12);
      flex-shrink: 0;
      line-height: 1;
    }

    .tile-ticker {
      font-weight: 700;
      letter-spacing: -0.02em;
      line-height: 1.12;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
      max-width: 94%;
    }

    .tile-pct {
      font-weight: 600;
      letter-spacing: -0.01em;
      line-height: 1.15;
      opacity: 0.96;
      white-space: nowrap;
    }

    .tile-sub {
      font-weight: 500;
      opacity: 0.88;
      white-space: nowrap;
      line-height: 1.15;
    }

    .tile-tag {
      position: absolute;
      top: 7px;
      right: 7px;
      font-size: 9px;
      font-weight: 600;
      letter-spacing: 0.04em;
      padding: 2px 7px;
      border-radius: 999px;
      background: rgba(0, 0, 0, 0.22);
      color: #ffffff;
      text-transform: uppercase;
    }

    /* Lightweight crisp Tooltip (zero blur cost while tracking cursor) */
    .tooltip {
      position: fixed;
      pointer-events: none;
      z-index: 90;
      background: #ffffff;
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 11px 14px;
      box-shadow: 0 10px 28px rgba(0, 0, 0, 0.14);
      min-width: 228px;
      font-size: 12px;
      display: none;
    }
    .tt-head {
      display: flex;
      align-items: center;
      gap: 9px;
      margin-bottom: 7px;
      padding-bottom: 7px;
      border-bottom: 1px solid var(--border);
    }
    .tt-dot {
      width: 10px;
      height: 10px;
      border-radius: 50%;
      flex-shrink: 0;
    }
    .tt-name { font-weight: 600; font-size: 13px; letter-spacing: -0.01em; }
    .tt-sub { color: var(--muted); font-size: 11px; }
    .tt-row {
      display: flex;
      justify-content: space-between;
      gap: 14px;
      padding: 2.5px 0;
    }
    .tt-row span:first-child { color: var(--muted); }
    .tt-row span:last-child { font-weight: 600; }

    /* List View */
    .list-view {
      display: none;
      border: 1px solid var(--border);
      border-radius: 18px;
      overflow-x: auto;
      background: #ffffff;
      box-shadow: 0 12px 34px rgba(0, 0, 0, 0.05);
    }
    .list-view table {
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
    }
    .list-view th, .list-view td {
      padding: 12px 14px;
      border-bottom: 1px solid var(--border);
      text-align: left;
      white-space: nowrap;
    }
    .list-view th {
      color: var(--muted);
      font-size: 11px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      background: rgba(245, 245, 247, 0.85);
      cursor: pointer;
    }
    .list-view th.num, .list-view td.num { text-align: right; }
    .list-view tbody tr {
      cursor: pointer;
      transition: background 0.14s ease;
    }
    .list-view tbody tr:hover { background: var(--chip-bg); }
    .list-view tbody tr:last-child td { border-bottom: none; }

    .pill-val {
      display: inline-block;
      padding: 3px 9px;
      border-radius: 999px;
      color: #fff;
      font-weight: 600;
      font-size: 12px;
      min-width: 66px;
      text-align: center;
    }

    /* Footer note */
    .foot-note {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      flex-wrap: wrap;
      margin-top: 12px;
      padding: 0 4px;
      font-size: 11.5px;
      color: var(--muted);
    }

    /* Apple Fluid Sheet Modal — 60/120fps compositor-only (transform + opacity) */
    .backdrop {
      position: fixed;
      inset: 0;
      background: rgba(0, 0, 0, 0.32);
      opacity: 0;
      z-index: 120;
      display: none;
      align-items: center;
      justify-content: center;
      padding: 20px;
      touch-action: none;
      will-change: opacity;
    }
    .backdrop.open { display: flex; }

    .modal {
      width: 100%;
      max-width: 790px;
      max-height: 92vh;
      overflow-y: auto;
      background: var(--sheet-bg);
      color: var(--text);
      border: 1px solid rgba(255, 255, 255, 0.65);
      border-radius: 22px;
      box-shadow: 0 28px 64px rgba(0, 0, 0, 0.22);
      transform-origin: center center;
      opacity: 0;
      will-change: transform, opacity;
    }
    .modal-wide { max-width: 920px; }

    .sheet-grabber {
      width: 36px;
      height: 5px;
      border-radius: 999px;
      background: rgba(60, 60, 67, 0.24);
      margin: 0 auto 10px;
      pointer-events: none;
    }

    .modal-top {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      padding: 12px 22px 15px;
      border-bottom: 1px solid var(--border);
      position: sticky;
      top: 0;
      background: #ffffff;
      z-index: 5;
      cursor: grab;
      user-select: none;
      touch-action: none;
    }
    .modal-top:active { cursor: grabbing; }
    .modal-identity {
      display: flex;
      align-items: center;
      gap: 14px;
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
      font-weight: 700;
      font-size: 17px;
      letter-spacing: -0.02em;
      box-shadow: 0 4px 12px rgba(0, 0, 0, 0.14);
      flex-shrink: 0;
    }
    .modal-title {
      margin: 0;
      font-size: 21px;
      font-weight: 700;
      letter-spacing: -0.025em;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .modal-tags {
      display: flex;
      align-items: center;
      gap: 6px;
      margin-top: 4px;
      flex-wrap: wrap;
    }
    .tag {
      font-size: 11px;
      font-weight: 600;
      padding: 2.5px 8px;
      border-radius: 999px;
      background: var(--chip-bg);
      color: var(--text);
      border: 1px solid transparent;
    }
    .tag-open { background: rgba(255, 149, 0, 0.14); color: #b25e00; }
    .tag-closed { background: rgba(0, 122, 255, 0.12); color: #0055b3; }

    .modal-nav {
      display: flex;
      align-items: center;
      gap: 7px;
      flex-shrink: 0;
    }
    .icon-btn {
      width: 32px;
      height: 32px;
      border: none;
      background: var(--chip-bg);
      color: var(--text);
      border-radius: 50%;
      cursor: pointer;
      font-size: 15px;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      transition: background 0.16s ease, transform 0.14s ease;
    }
    .icon-btn:hover { background: #e5e5ea; }
    .icon-btn:active { transform: scale(0.92); }

    .hero-strip {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
      gap: 10px;
      padding: 18px 22px 4px;
      background: var(--sheet-bg);
    }
    .hero-cell {
      padding: 14px 16px;
      background: #ffffff;
      border-radius: 14px;
      border: 1px solid var(--border);
    }
    .hero-cell.colored {
      color: #ffffff;
      border-color: transparent;
    }
    .hero-k {
      font-size: 10.5px;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      font-weight: 600;
      opacity: 0.85;
      margin-bottom: 4px;
    }
    .hero-v {
      font-size: 24px;
      font-weight: 700;
      letter-spacing: -0.025em;
      line-height: 1.1;
    }
    .hero-sub {
      font-size: 11.5px;
      margin-top: 3px;
      opacity: 0.9;
    }

    .modal-body {
      padding: 16px 22px 24px;
    }
    .sec-title {
      font-size: 11px;
      font-weight: 600;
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
      border-radius: 14px;
      overflow: hidden;
    }
    .dg-cell {
      background: var(--surface-alt);
      padding: 12px 14px;
    }
    .dg-k { font-size: 11px; color: var(--muted); margin-bottom: 3px; }
    .dg-v { font-size: 14.5px; font-weight: 600; color: var(--text); letter-spacing: -0.01em; }

    .sub-bars {
      display: grid;
      gap: 10px;
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 14px 16px;
      background: var(--surface-alt);
    }
    .sub-bar-row {
      display: grid;
      grid-template-columns: 78px 1fr 68px;
      align-items: center;
      gap: 10px;
      font-size: 12.5px;
    }
    .sub-bar-track {
      height: 8px;
      background: rgba(118, 118, 128, 0.16);
      border-radius: 999px;
      overflow: hidden;
    }
    .sub-bar-fill { height: 100%; border-radius: 999px; }

    .ctx-banner {
      border: 1px solid var(--border);
      border-left: 4px solid var(--g2);
      background: var(--surface-alt);
      border-radius: 14px;
      padding: 13px 16px;
      font-size: 13px;
      line-height: 1.5;
      color: var(--text);
    }

    .ext-link {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 8px 15px;
      border-radius: 999px;
      background: var(--text);
      color: #ffffff;
      text-decoration: none;
      font-size: 12.5px;
      font-weight: 600;
      transition: opacity 0.16s ease, transform 0.14s ease;
    }
    .ext-link:hover { opacity: 0.88; }
    .ext-link:active { transform: scale(0.97); }

    .stats-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
      gap: 14px;
    }
    .stats-card {
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 15px 17px;
      background: var(--surface-alt);
    }
    .stats-card h3 {
      margin: 0 0 8px;
      font-size: 13.5px;
      font-weight: 600;
      letter-spacing: -0.01em;
    }
    .mini-table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
    .mini-table th, .mini-table td {
      padding: 8px 8px;
      border-bottom: 1px solid var(--border);
      text-align: left;
    }
    .mini-table tr:last-child td { border-bottom: none; }
    .mini-table th { color: var(--muted); font-size: 11px; font-weight: 600; text-transform: uppercase; }
    .mini-table th.num, .mini-table td.num { text-align: right; }

    @media (prefers-reduced-motion: reduce) {
      .tile, .modal, .seg-btn, .tb-btn, .tb-search, .icon-btn, .seg-indicator {
        transition: none !important;
        animation: none !important;
      }
      .tile:hover { transform: none !important; }
    }
    @media (prefers-reduced-transparency: reduce), (prefers-contrast: more) {
      .toolbar, .tooltip, .modal-top {
        background: #ffffff;
        color: #1d1d1f;
        backdrop-filter: none;
        -webkit-backdrop-filter: none;
      }
    }
    @media (prefers-contrast: more) {
      :root {
        --border: rgba(0, 0, 0, 0.35);
        --border-strong: rgba(0, 0, 0, 0.55);
        --muted: #3a3a3c;
      }
      .toolbar, .heatmap-shell, .list-view, .modal, .stats-card, .detail-grid, .hero-cell, .ctx-banner {
        border-width: 1.5px;
      }
    }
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
            <option value="live">Live Active IPOs</option>
            <option value="recent">Recent Market</option>
            <option value="all">All Historical</option>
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
          <svg viewBox="0 0 24 24" fill="none" stroke-width="2"><rect x="3" y="3" width="7" height="7" rx="1.5" fill="#ff3b30" stroke="none"/><rect x="14" y="3" width="7" height="7" rx="1.5" fill="#248a3d" stroke="none"/><rect x="3" y="14" width="7" height="7" rx="1.5" fill="#145e2a" stroke="none"/><rect x="14" y="14" width="7" height="7" rx="1.5" fill="#aeaeb2" stroke="none"/></svg>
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
        <div class="seg-control" role="tablist" aria-label="View mode">
          <div class="seg-indicator" id="segIndicator"></div>
          <button id="segHeatmap" class="seg-btn active" type="button">Heatmap</button>
          <button id="segTable" class="seg-btn" type="button">Table</button>
        </div>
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
      "#007aff", "#34c759", "#5856d6", "#ff9500", "#ff2d55",
      "#00a9b5", "#af52de", "#ff3b30", "#30b0c7", "#48484a"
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

    const SCALE_COLORS = ["#a8202c", "#d93644", "#e3727b", "#8e8e93", "#4ba670", "#248a3d", "#15612b"];

    function colorForValue(v) {
      if (v == null || Number.isNaN(v)) return "#8e8e93";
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

    function getYearBounds() {
      const years = DATA.historical_ipos.map(d => d.year).filter(Boolean);
      const minY = years.length ? Math.min(...years) : 2020;
      const maxY = years.length ? Math.max(...years) : new Date().getFullYear();
      return { minY, maxY, recentFrom: Math.max(minY, maxY - 1) };
    }

    function updateScopeLabels() {
      const { minY, maxY, recentFrom } = getYearBounds();
      const liveCount = DATA.live_ipos.length;
      const recentCount = DATA.historical_ipos.filter(d => d.year >= recentFrom).length;
      const allCount = DATA.historical_ipos.length;
      const sel = document.getElementById("scopeSel");
      sel.options[0].textContent = `Live Active IPOs (${liveCount.toLocaleString("en-IN")})`;
      sel.options[1].textContent = `${recentFrom}–${maxY} Market (${recentCount.toLocaleString("en-IN")})`;
      sel.options[2].textContent = `All Historical ${minY}–${String(maxY).slice(-2)} (${allCount.toLocaleString("en-IN")})`;
    }

    function getActiveDataset() {
      const { recentFrom } = getYearBounds();
      let base;
      if (state.scope === "live") base = DATA.live_ipos;
      else if (state.scope === "recent") base = DATA.historical_ipos.filter(d => d.year >= recentFrom);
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
          el.style.borderRadius = minDim < 36 ? "4px" : (minDim < 70 ? "7px" : "10px");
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
          el.addEventListener("click", () => openDetail(item.id, el));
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
        tr.addEventListener("click", () => openDetail(tr.dataset.id, tr));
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
        <stop offset="0%" stop-color="#ff3b30"/><stop offset="${Math.max(0, Math.min(100, ((0 - lo) / (hi - lo)) * 100))}%" stop-color="#aeaeb2"/><stop offset="100%" stop-color="#248a3d"/>
      </linearGradient></defs>`;
      svg += `<rect x="${padL}" y="30" width="${W - padL - padR}" height="8" rx="4" fill="url(#tvGrad)" opacity="0.35"/>`;
      svg += `<line x1="${x0}" y1="22" x2="${x0}" y2="46" stroke="#6e6e73" stroke-width="1.5" stroke-dasharray="3 2"/>`;
      svg += `<text x="${x0}" y="60" text-anchor="middle" fill="#6e6e73" font-size="10.5">0%</text>`;

      // 80% empirical range bar
      svg += `<rect x="${x(item.pred_range_pct[0])}" y="27" width="${Math.max(2, x(item.pred_range_pct[1]) - x(item.pred_range_pct[0]))}" height="14" rx="3" fill="#007aff" opacity="0.22" stroke="#007aff" stroke-width="1.2"/>`;

      // Tracker spread bar
      if (item.tracker_pct_range) {
        svg += `<rect x="${x(item.tracker_pct_range[0])}" y="32" width="${Math.max(2, x(item.tracker_pct_range[1]) - x(item.tracker_pct_range[0]))}" height="4" rx="2" fill="#248a3d" opacity="0.75"/>`;
      }

      // Pred point
      const px = x(item.pred_gmp_pct);
      svg += `<circle cx="${px}" cy="34" r="6" fill="#007aff" stroke="#fff" stroke-width="2"/>`;
      svg += `<text x="${px}" y="18" text-anchor="middle" fill="#007aff" font-size="11" font-weight="700">Pred ${fmtPct(item.pred_gmp_pct, 1)}</text>`;

      // Market point
      if (item.market_gmp_pct != null) {
        const mx = x(item.market_gmp_pct);
        svg += `<rect x="${mx - 5}" y="29" width="10" height="10" transform="rotate(45 ${mx} 34)" fill="#248a3d" stroke="#fff" stroke-width="1.8"/>`;
        svg += `<text x="${mx}" y="68" text-anchor="middle" fill="#145e2a" font-size="11" font-weight="700">Mkt ${fmtPct(item.market_gmp_pct, 1)}</text>`;
      }

      svg += `<text x="${padL}" y="60" text-anchor="start" fill="#6e6e73" font-size="10">${lo}%</text>`;
      svg += `<text x="${W - padR}" y="60" text-anchor="end" fill="#6e6e73" font-size="10">+${hi}%</text>`;

      return `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;border:1px solid var(--border);border-radius:6px;background:var(--surface-alt);">${svg}</svg>`;
    }

    // --- Apple WWDC Fluid Interface Physics Engine (zero dependencies) ---
    const reducedMotionMQ = window.matchMedia("(prefers-reduced-motion: reduce)");
    const reducedTransparencyMQ = window.matchMedia("(prefers-reduced-transparency: reduce)");
    const wantsReducedMotion = () => reducedMotionMQ.matches;

    function project(initialVelocityPxPerSec, decelerationRate = 0.998) {
      return (initialVelocityPxPerSec / 1000) * decelerationRate / (1 - decelerationRate);
    }

    function rubberband(overshoot, dimension, constant = 0.55) {
      const sign = overshoot < 0 ? -1 : 1;
      const abs = Math.abs(overshoot);
      return sign * (abs * dimension * constant) / (dimension + constant * abs);
    }

    function createSpring(initialValue, onUpdate) {
      let value = initialValue;
      let velocity = 0;
      let target = initialValue;
      let dampingRatio = 1.0;
      let response = 0.35;
      let rafId = null;
      let lastTime = 0;
      let onRest = null;

      function stop() {
        if (rafId !== null) {
          cancelAnimationFrame(rafId);
          rafId = null;
        }
      }

      function step(now) {
        const frameDt = Math.min((now - lastTime) / 1000, 0.05);
        lastTime = now;
        // Fixed 120Hz sub-stepping prevents frame-drop overshoot/stutter
        const subStep = 1 / 120;
        let remaining = frameDt;
        const omega = (2 * Math.PI) / Math.max(response, 0.05);
        const stiffness = omega * omega;
        const damping = 2 * dampingRatio * omega;
        let guard = 0;
        while (remaining > 0 && guard < 6) {
          const dt = Math.min(remaining, subStep);
          const accel = -stiffness * (value - target) - damping * velocity;
          velocity += accel * dt;
          value += velocity * dt;
          remaining -= dt;
          guard++;
        }

        onUpdate(value);

        if (Math.abs(target - value) < 0.002 && Math.abs(velocity) < 0.02) {
          value = target;
          velocity = 0;
          onUpdate(value);
          rafId = null;
          if (onRest) {
            const cb = onRest;
            onRest = null;
            cb();
          }
          return;
        }
        rafId = requestAnimationFrame(step);
      }

      return {
        getValue: () => value,
        getVelocity: () => velocity,
        setImmediate(v) {
          stop();
          value = v;
          target = v;
          velocity = 0;
          onRest = null;
          onUpdate(value);
        },
        to(nextTarget, opts = {}) {
          target = nextTarget;
          dampingRatio = opts.damping ?? 1.0;
          response = opts.response ?? 0.34;
          if (typeof opts.velocity === "number") velocity = opts.velocity;
          onRest = opts.onComplete ?? null;
          if (wantsReducedMotion()) {
            this.setImmediate(target);
            if (opts.onComplete) opts.onComplete();
            return;
          }
          if (rafId === null) {
            lastTime = performance.now();
            rafId = requestAnimationFrame(step);
          }
        },
        stop
      };
    }

    // Track sheet animation + drag-to-dismiss state per modal
    const sheets = new Map();

    function ensureSheet(backdropId, modalId, onDismissComplete) {
      if (sheets.has(backdropId)) return sheets.get(backdropId);
      const backdrop = document.getElementById(backdropId);
      const modal = document.getElementById(modalId);
      const ctx = {
        backdrop,
        modal,
        isOpen: false,
        isDragging: false,
        yOffset: 0,
        originX: "50%",
        originY: "50%",
        blurCap: 12,
        dimCap: 0.34,
        progressSpring: null,
        ySpring: null,
        paint() {
          // Compositor-only: transform + opacity (zero per-frame blur/repaint lag!)
          const p = Math.max(0, Math.min(1.06, ctx.progressSpring.getValue()));
          const pClamped = Math.max(0, Math.min(1, p));
          const dragFade = Math.max(0.25, 1 - Math.max(0, ctx.yOffset) / 420);
          const alpha = pClamped * dragFade;
          const scale = wantsReducedMotion() ? 1 : (0.93 + 0.07 * p);
          const ty = wantsReducedMotion() ? 0 : ((1 - p) * 16 + ctx.yOffset);

          modal.style.transformOrigin = `${ctx.originX} ${ctx.originY}`;
          modal.style.transform = `translate3d(0, ${ty.toFixed(2)}px, 0) scale(${scale.toFixed(4)})`;
          modal.style.opacity = `${Math.max(0, Math.min(1, p * 1.2)).toFixed(3)}`;
          backdrop.style.opacity = `${alpha.toFixed(3)}`;
        },
        open(triggerEl) {
          if (triggerEl && triggerEl.getBoundingClientRect) {
            const tr = triggerEl.getBoundingClientRect();
            const cx = tr.left + tr.width / 2;
            const cy = tr.top + tr.height / 2;
            // Anchor scale origin relative to the viewport-centered modal
            const ox = Math.max(12, Math.min(88, (cx / window.innerWidth) * 100));
            const oy = Math.max(12, Math.min(88, (cy / window.innerHeight) * 100));
            ctx.originX = `${ox.toFixed(1)}%`;
            ctx.originY = `${oy.toFixed(1)}%`;
          } else {
            ctx.originX = "50%";
            ctx.originY = "50%";
          }
          backdrop.classList.add("open");
          ctx.isOpen = true;
          ctx.ySpring.setImmediate(0);
          ctx.progressSpring.to(1, { damping: 1.0, response: 0.34 });
        },
        close(velocityY = 0) {
          if (!ctx.isOpen) return;
          ctx.isOpen = false;
          // Velocity-aware exit (interruptible if user clicks again mid-flight)
          ctx.progressSpring.to(0, {
            damping: 1.0,
            response: 0.24,
            velocity: velocityY > 0 ? -Math.min(velocityY / 420, 4.5) : 0,
            onComplete: () => {
              if (!ctx.isOpen) {
                backdrop.classList.remove("open");
                ctx.ySpring.setImmediate(0);
                if (onDismissComplete) onDismissComplete();
              }
            }
          });
        },
        bindDrag(handleEl) {
          if (!handleEl) return;
          let activePointer = null;
          let startY = 0;
          let startOffset = 0;
          let samples = [];

          handleEl.addEventListener("pointerdown", (e) => {
            if (e.target.closest("button, a")) return;
            if (wantsReducedMotion()) return;
            activePointer = e.pointerId;
            handleEl.setPointerCapture(e.pointerId);
            ctx.isDragging = true;
            ctx.ySpring.stop();
            startY = e.clientY;
            startOffset = ctx.yOffset;
            samples = [{ y: e.clientY, t: performance.now() }];
          });

          handleEl.addEventListener("pointermove", (e) => {
            if (e.pointerId !== activePointer) return;
            const rawDelta = e.clientY - startY;
            const rawOffset = startOffset + rawDelta;
            // Rubber-band when pulling upward past the natural resting position (0)
            ctx.yOffset = rawOffset < 0
              ? rubberband(rawOffset, Math.max(modal.offsetHeight, 360), 0.55)
              : rawOffset;
            const now = performance.now();
            samples.push({ y: e.clientY, t: now });
            while (samples.length > 2 && now - samples[0].t > 90) samples.shift();
            ctx.paint();
          });

          function release(e) {
            if (e.pointerId !== activePointer) return;
            activePointer = null;
            ctx.isDragging = false;
            const first = samples[0];
            const last = samples[samples.length - 1];
            const dt = last && first ? Math.max((last.t - first.t) / 1000, 0.016) : 0.016;
            const velocityY = last && first ? (last.y - first.y) / dt : 0; // px/s
            const projected = ctx.yOffset + project(velocityY, 0.996);

            if (projected > 155 || ctx.yOffset > 130) {
              ctx.close(Math.max(velocityY, 320));
            } else {
              // Snap back home with velocity handoff & gentle momentum damping
              ctx.ySpring.to(0, { damping: 0.82, response: 0.32, velocity: velocityY });
            }
          }

          handleEl.addEventListener("pointerup", release);
          handleEl.addEventListener("pointercancel", release);
        }
      };

      ctx.progressSpring = createSpring(0, () => ctx.paint());
      ctx.ySpring = createSpring(0, (v) => {
        ctx.yOffset = v;
        ctx.paint();
      });
      sheets.set(backdropId, ctx);
      return ctx;
    }

    // Sliding spring pill for segmented control
    const segSpring = createSpring(0, (x) => {
      const ind = document.getElementById("segIndicator");
      if (ind) ind.style.transform = `translate3d(${x.toFixed(2)}px, 0, 0)`;
    });

    function syncSegmentedIndicator(immediate = false) {
      const activeBtn = state.viewMode === "heatmap"
        ? document.getElementById("segHeatmap")
        : document.getElementById("segTable");
      const ind = document.getElementById("segIndicator");
      if (!activeBtn || !ind) return;
      const targetX = activeBtn.offsetLeft - 2;
      ind.style.width = `${activeBtn.offsetWidth}px`;
      if (immediate) segSpring.setImmediate(targetX);
      else segSpring.to(targetX, { damping: 0.88, response: 0.28 });
    }

    function openDetail(id, triggerEl = null) {
      const item = state.renderedItems.find(d => d.id === id)
        || DATA.live_ipos.find(d => d.id === id)
        || DATA.historical_ipos.find(d => d.id === id);
      if (!item) return;
      const wasOpen = state.activeId !== null;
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
        <div class="modal-top" id="detailDragHandle">
          <div style="width:100%;">
            <div class="sheet-grabber" style="margin:0 auto 10px;"></div>
            <div style="display:flex;align-items:center;justify-content:space-between;gap:12px;">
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
              ${subBar("QIB", item.qib_sub, "#145e2a")}
              ${subBar("NII / HNI", item.nii_sub, "#248a3d")}
              ${subBar("Retail", item.retail_sub, "#4da36f")}
              ${subBar("Total", item.total_sub, "#007aff")}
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

      const sheet = ensureSheet("detailBackdrop", "detailModal", () => {
        state.activeId = null;
      });
      sheet.bindDrag(document.getElementById("detailDragHandle"));
      if (!wasOpen) sheet.open(triggerEl);
      document.getElementById("closeDetailBtn").onclick = () => closeDetail();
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
      const sheet = sheets.get("detailBackdrop");
      if (sheet) sheet.close();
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
        svg += `<text x="${padL - 6}" y="${y(t) + 3}" text-anchor="end" fill="#6e6e73" font-size="9.5">${labelsFmt(t)}</text>`;
      }
      const slot = iW / items.length;
      const bw = slot * 0.34;
      items.forEach((d, i) => {
        const gx = padL + i * slot + slot * 0.14;
        if (keys.length === 2 && colors.stacked) {
          const total = d[keys[0]] + d[keys[1]];
          svg += `<rect x="${gx + 4}" y="${y(d[keys[0]])}" width="${bw * 1.6}" height="${Math.max(1, y(0) - y(d[keys[0]]))}" fill="${colors.c[0]}"/>`;
          svg += `<rect x="${gx + 4}" y="${y(total)}" width="${bw * 1.6}" height="${Math.max(0, y(d[keys[0]]) - y(total))}" fill="${colors.c[1]}"/>`;
          svg += `<text x="${gx + 4 + bw * 0.8}" y="${y(total) - 4}" text-anchor="middle" fill="#1d1d1f" font-size="9" font-weight="700">${total}</text>`;
        } else {
          keys.forEach((k, ki) => {
            svg += `<rect x="${gx + ki * (bw + 2)}" y="${y(d[k])}" width="${bw}" height="${Math.max(1, y(0) - y(d[k]))}" fill="${colors.c[ki]}"/>`;
          });
        }
        svg += `<text x="${padL + i * slot + slot / 2}" y="${H - 22}" text-anchor="middle" fill="#1d1d1f" font-size="9.5" font-weight="700">${d.bucket || d.year}</text>`;
        svg += `<text x="${padL + i * slot + slot / 2}" y="${H - 9}" text-anchor="middle" fill="#6e6e73" font-size="8.5">${d.count !== undefined && d.bucket ? "n=" + d.count : "med " + d.med_gmp + "%"}</text>`;
      });
      return `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">${svg}</svg>`;
    }

    function openStats() {
      const m = DATA.model_summary;
      const c = DATA.calibration;
      document.getElementById("statsModal").innerHTML = `
        <div class="modal-top" id="statsDragHandle">
          <div style="width:100%;">
            <div class="sheet-grabber" style="margin:0 auto 10px;"></div>
            <div style="display:flex;align-items:center;justify-content:space-between;gap:12px;">
              <div>
                <h2 class="modal-title">Model Benchmark &amp; Historical Calibration</h2>
                <div class="top-meta">Trained on ${m.n_samples.toLocaleString("en-IN")} real Indian IPOs (${m.n_mainboard} Mainboard, ${m.n_sme} SME | ${m.date_min} to ${m.date_max})</div>
              </div>
              <button class="icon-btn" id="closeStatsBtn">✕</button>
            </div>
          </div>
        </div>
        <div class="hero-strip">
          <div class="hero-cell colored" style="background:#248a3d">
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
                ${buildBarChartSvg(DATA.sub_buckets, ["med_gmp", "med_list"], { c: ["#007aff", "#248a3d"], stacked: false }, v => v + "%")}
              </div>
              <div class="stats-card">
                <h3>Historical IPOs by Year (Mainboard + SME)</h3>
                ${buildBarChartSvg(DATA.yearly, ["mainboard", "sme"], { c: ["#007aff", "#248a3d"], stacked: true }, v => v)}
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
      const statsSheet = ensureSheet("statsBackdrop", "statsModal");
      statsSheet.bindDrag(document.getElementById("statsDragHandle"));
      statsSheet.open(document.getElementById("statsBtn"));
      document.getElementById("closeStatsBtn").onclick = () => statsSheet.close();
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
    document.getElementById("segHeatmap").addEventListener("click", () => {
      state.viewMode = "heatmap";
      document.getElementById("segHeatmap").classList.add("active");
      document.getElementById("segTable").classList.remove("active");
      syncSegmentedIndicator();
      renderAll();
    });
    document.getElementById("segTable").addEventListener("click", () => {
      state.viewMode = "table";
      document.getElementById("segTable").classList.add("active");
      document.getElementById("segHeatmap").classList.remove("active");
      syncSegmentedIndicator();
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
      if (e.target.id === "statsBackdrop") {
        const s = sheets.get("statsBackdrop");
        if (s) s.close();
      }
    });

    window.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        closeDetail();
        const s = sheets.get("statsBackdrop");
        if (s) s.close();
      } else if (state.activeId && e.key === "ArrowRight") {
        stepDetail(1);
      } else if (state.activeId && e.key === "ArrowLeft") {
        stepDetail(-1);
      }
    });

    let resizeTimer;
    window.addEventListener("resize", () => {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(() => {
        syncSegmentedIndicator(true);
        if (state.viewMode === "heatmap") renderHeatmap();
      }, 90);
    });

    updateScopeLabels();
    renderAll();
    requestAnimationFrame(() => syncSegmentedIndicator(true));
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
