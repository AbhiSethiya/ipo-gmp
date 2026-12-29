"""Real-Data Live Indian IPO GMP Predictor.

Trains ML regression models on real historical Indian IPO data (2020–2026,
Mainboard & SME), fetches currently active Indian IPOs with live subscription
figures from public web pages (gmptoday.in + ipoji.com), and compares each
IPO's predicted GMP against its live reported grey market median quote.

Data sources (public, no API key required):
  - Historical training CSV:
      amansingh2116/ipo_analysis (ipo_gmp_2019_2026_clean.csv) on GitHub
      Cached locally at data/real_ipo_history.csv after first download.
  - Live active IPOs, issue sizes & reported grey market median quotes:
      https://gmptoday.in/
  - Fresher live subscription cross-check (optional fallback if unavailable):
      https://www.ipoji.com/ipo-gmp

Note:
    Grey market premiums are unofficial, unregulated OTC quotes that change
    rapidly. Treat predictions as statistical estimates, not financial advice.

Usage examples:
    # Train on real historical data & predict GMP for all active Indian IPOs
    python live_ipo_gmp_predictor.py

    # Include recently closed (allotment/pre-listing) IPOs as well
    python live_ipo_gmp_predictor.py --include-closed

    # Refresh cached historical CSV and export predictions to CSV
    python live_ipo_gmp_predictor.py --refresh-data --include-closed --save-csv live_predictions.csv

    # Machine-readable JSON output
    python live_ipo_gmp_predictor.py --json
"""

from __future__ import annotations

import argparse
import html as html_lib
import io
import json
import math
import re
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

HISTORICAL_CSV_URL = (
    "https://raw.githubusercontent.com/amansingh2116/ipo_analysis/main/ipo_gmp_2019_2026_clean.csv"
)
GMPTODAY_HOME_URL = "https://gmptoday.in/"
GMPTODAY_BASE_URL = "https://gmptoday.in"
IPOJI_GMP_URL = "https://www.ipoji.com/ipo-gmp"

DEFAULT_CACHE_PATH = Path(__file__).resolve().parent / "data" / "real_ipo_history.csv"
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "data" / "live_gmp_model.joblib"

HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-IN,en;q=0.9",
}

FEATURE_COLS = [
    "issue_price",
    "log_issue_price",
    "issue_size_cr",
    "log_issue_size",
    "total_sub",
    "log_total_sub",
    "is_sme",
    "sub_x_sme",
    "size_x_sme",
    "log_sub_per_size",
]


def fetch_text(url: str, timeout: int = 20) -> str:
    """Fetch a public URL over HTTP(S) as UTF-8 text."""
    req = urllib.request.Request(url, headers=HTTP_HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def parse_number(value: Any) -> float:
    """Extract a signed floating-point number from formatted INR/multiple text."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return float("nan")
    s = html_lib.unescape(str(value))
    s = (
        s.replace("₹", "")
        .replace("Rs.", "")
        .replace("Rs", "")
        .replace(",", "")
        .replace("Cr", "")
        .replace("×", "")
        .replace("x", "")
        .replace("−", "-")
        .replace("–", "-")
        .strip()
    )
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    return float(m.group(0)) if m else float("nan")


def normalize_name(name: str) -> str:
    """Normalize an IPO name for fuzzy matching across tracking sites."""
    s = html_lib.unescape(name).lower()
    s = re.sub(r"\b(ipo|sme|limited|ltd|india|the|industries|technologies|tech)\b", " ", s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def load_historical_data(
    cache_path: Path = DEFAULT_CACHE_PATH, refresh: bool = False
) -> pd.DataFrame:
    """Load and clean the real 2020–2026 Indian IPO GMP dataset."""
    if refresh or not cache_path.exists():
        print(f"Downloading real historical IPO dataset from GitHub...", file=sys.stderr)
        raw_csv = fetch_text(HISTORICAL_CSV_URL, timeout=30)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(raw_csv, encoding="utf-8")
        source_text = raw_csv
    else:
        source_text = cache_path.read_text(encoding="utf-8")

    raw = pd.read_csv(io.StringIO(source_text))
    # Keep only rows where GMP was actually recorded (Estimated Price is populated).
    raw = raw[raw["Estimated Price"].notna()].copy()

    df = pd.DataFrame(
        {
            "ipo_name": raw["IPO"].astype(str).str.strip(),
            "ipo_type": np.where(raw["is_sme"].astype(bool), "SME", "Mainboard"),
            "listing_date": pd.to_datetime(raw["Listing Date"], errors="coerce"),
            "issue_price": raw["IPO Price"].apply(parse_number),
            "issue_size_cr": raw["IPO Size"].apply(parse_number),
            "total_sub": raw["Sub"].apply(parse_number),
            "gmp_rs": raw["GMP"].apply(parse_number),
            "actual_listing_gain_pct": pd.to_numeric(
                raw["~str_listing_gain_in_per"], errors="coerce"
            ),
        }
    )

    df = df.dropna(subset=["listing_date", "issue_price", "issue_size_cr", "total_sub", "gmp_rs"])
    df = df[df["issue_price"] > 0].copy()
    df["gmp_pct"] = (df["gmp_rs"] / df["issue_price"]) * 100.0
    df = df.sort_values("listing_date").reset_index(drop=True)
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build identical train/serve features available for live active IPOs."""
    out = pd.DataFrame(index=df.index)
    price = pd.to_numeric(df["issue_price"], errors="coerce").clip(lower=1.0)
    size = pd.to_numeric(df["issue_size_cr"], errors="coerce").clip(lower=0.1)
    sub = pd.to_numeric(df["total_sub"], errors="coerce").clip(lower=0.0)
    is_sme = (df["ipo_type"].astype(str).str.upper() == "SME").astype(float)

    out["issue_price"] = price
    out["log_issue_price"] = np.log1p(price)
    out["issue_size_cr"] = size
    out["log_issue_size"] = np.log1p(size)
    out["total_sub"] = sub
    out["log_total_sub"] = np.log1p(sub)
    out["is_sme"] = is_sme
    out["sub_x_sme"] = out["log_total_sub"] * is_sme
    out["size_x_sme"] = out["log_issue_size"] * is_sme
    out["log_sub_per_size"] = np.log1p(sub) - np.log1p(size / 100.0)
    return out[FEATURE_COLS]


def get_candidate_models() -> dict[str, Pipeline]:
    """Return regression pipelines to compare via chronological CV."""
    return {
        "Ridge": Pipeline(
            [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()), ("model", Ridge(alpha=2.0))]
        ),
        "Huber": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", HuberRegressor(alpha=1.0, max_iter=500)),
            ]
        ),
        "GradientBoosting": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    GradientBoostingRegressor(
                        loss="absolute_error",
                        n_estimators=220,
                        learning_rate=0.05,
                        max_depth=3,
                        subsample=0.85,
                        random_state=42,
                    ),
                ),
            ]
        ),
        "RandomForest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=260,
                        max_depth=8,
                        min_samples_leaf=5,
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def evaluate_and_fit_target(
    X: pd.DataFrame, y: pd.Series, ipo_types: pd.Series, model_name_override: str | None = None
) -> dict[str, Any]:
    """Run TimeSeriesSplit CV, choose best model by MAE, and refit on all rows."""
    tscv = TimeSeriesSplit(n_splits=5)
    candidates = get_candidate_models()
    if model_name_override is not None:
        candidates = {model_name_override: candidates[model_name_override]}

    metrics: list[dict[str, Any]] = []
    best_name = ""
    best_mae = math.inf
    best_eval_df: pd.DataFrame | None = None

    for name, pipe in candidates.items():
        y_true_parts: list[np.ndarray] = []
        y_pred_parts: list[np.ndarray] = []
        type_parts: list[np.ndarray] = []

        for train_idx, test_idx in tscv.split(X):
            pipe.fit(X.iloc[train_idx], y.iloc[train_idx])
            y_pred_parts.append(pipe.predict(X.iloc[test_idx]))
            y_true_parts.append(y.iloc[test_idx].to_numpy())
            type_parts.append(ipo_types.iloc[test_idx].to_numpy())

        y_eval = np.concatenate(y_true_parts)
        preds = np.concatenate(y_pred_parts)
        types_eval = np.concatenate(type_parts)

        mae = float(mean_absolute_error(y_eval, preds))
        rmse = float(np.sqrt(mean_squared_error(y_eval, preds)))
        r2 = float(r2_score(y_eval, preds))
        dir_acc = float(np.mean((preds > 0) == (y_eval > 0)) * 100.0)

        metrics.append(
            {
                "model": name,
                "mae_pct": round(mae, 2),
                "rmse_pct": round(rmse, 2),
                "r2": round(r2, 3),
                "direction_acc_pct": round(dir_acc, 1),
            }
        )

        if mae < best_mae:
            best_mae = mae
            best_name = name
            best_eval_df = pd.DataFrame(
                {"y_true": y_eval, "y_pred": preds, "ipo_type": types_eval}
            )

    assert best_eval_df is not None
    # Empirical 10th/90th percentile residual bounds separately for Mainboard vs SME
    residuals = best_eval_df["y_true"] - best_eval_df["y_pred"]
    segment_bounds: dict[str, list[float]] = {}
    segment_mae: dict[str, float] = {}
    for seg in ["Mainboard", "SME"]:
        mask = best_eval_df["ipo_type"] == seg
        if mask.sum() >= 15:
            seg_res = residuals[mask]
            segment_bounds[seg] = [
                round(float(np.quantile(seg_res, 0.10)), 2),
                round(float(np.quantile(seg_res, 0.90)), 2),
            ]
            segment_mae[seg] = round(float(np.mean(np.abs(seg_res))), 2)
        else:
            segment_bounds[seg] = [
                round(float(np.quantile(residuals, 0.10)), 2),
                round(float(np.quantile(residuals, 0.90)), 2),
            ]
            segment_mae[seg] = round(best_mae, 2)

    final_pipe = candidates[best_name]
    final_pipe.fit(X, y)

    return {
        "best_model_name": best_name,
        "pipeline": final_pipe,
        "metrics": sorted(metrics, key=lambda r: r["mae_pct"]),
        "segment_bounds_80": segment_bounds,
        "segment_mae": segment_mae,
    }


def train_models(df: pd.DataFrame) -> dict[str, Any]:
    """Train both the GMP% model and companion actual listing-gain% model."""
    X = engineer_features(df)
    gmp_art = evaluate_and_fit_target(X, df["gmp_pct"], df["ipo_type"])

    valid_list = df["actual_listing_gain_pct"].notna()
    list_art = evaluate_and_fit_target(
        X.loc[valid_list],
        df.loc[valid_list, "actual_listing_gain_pct"],
        df.loc[valid_list, "ipo_type"],
        model_name_override=gmp_art["best_model_name"],
    )

    return {
        "trained_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "n_samples": len(df),
        "n_mainboard": int((df["ipo_type"] == "Mainboard").sum()),
        "n_sme": int((df["ipo_type"] == "SME").sum()),
        "date_min": df["listing_date"].min().strftime("%Y-%m-%d"),
        "date_max": df["listing_date"].max().strftime("%Y-%m-%d"),
        "gmp_model": gmp_art,
        "listing_model": list_art,
    }


def _strip_tags_to_pipe(raw_html: str) -> str:
    cleaned = re.sub(r"<script.*?</script>|<style.*?</style>", " ", raw_html, flags=re.S | re.I)
    cleaned = re.sub(r"<[^>]+>", " | ", cleaned)
    cleaned = html_lib.unescape(cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _parse_gmptoday_detail(
    slug: str,
    status: str,
    hint_name: str = "",
    hint_type: str = "",
    hint_price: float = float("nan"),
) -> dict[str, Any] | None:
    """Fetch and parse a single IPO page from gmptoday.in."""
    url = GMPTODAY_BASE_URL + slug
    try:
        raw_html = fetch_text(url, timeout=18)
    except (urllib.error.URLError, TimeoutError, OSError):
        return None

    plain = _strip_tags_to_pipe(raw_html)

    def grab(pattern: str) -> str | None:
        m = re.search(pattern, plain, flags=re.I)
        return m.group(1).strip() if m else None

    # Prefer clean name from homepage card, else strip boilerplate from <h1>
    if hint_name:
        name = hint_name
    else:
        h1_match = re.search(r"<h1[^>]*>(.*?)</h1>", raw_html, flags=re.S | re.I)
        if h1_match:
            name = html_lib.unescape(re.sub(r"<[^>]+>", " ", h1_match.group(1)))
            name = re.sub(r"\s+", " ", name).strip()
            name = re.sub(r"\s*IPO\b.*$", "", name, flags=re.I).strip()
        else:
            name = slug.strip("/").split("/")[-1].replace("-", " ").title()

    # Mainboard vs SME (homepage card hint is most reliable; check Exchange/Segment table too)
    if hint_type in ("SME", "Mainboard"):
        ipo_type = hint_type
    elif re.search(r"Exchange\s*\|\s*\|\s*(NSE SME|BSE SME|NSE Emerge)", plain, flags=re.I):
        ipo_type = "SME"
    elif re.search(r"Segment\s*\|\s*\|\s*SME", plain, flags=re.I):
        ipo_type = "SME"
    else:
        ipo_type = "Mainboard"

    # Price band upper limit (fallback to fixed-price homepage hint)
    price_band_txt = grab(r"Price band\s*\|\s*\|\s*(₹[\d,.\u2013\-]+)")
    issue_price = float("nan")
    if price_band_txt:
        nums = re.findall(r"\d+(?:,\d+)*(?:\.\d+)?", price_band_txt)
        if nums:
            issue_price = float(nums[-1].replace(",", ""))
    if math.isnan(issue_price) and not math.isnan(hint_price):
        issue_price = hint_price
        price_band_txt = f"₹{hint_price:g} (fixed)"

    # Issue size (Rs. Cr)
    issue_size_txt = grab(r"Issue size\s*\|\s*\|\s*(₹[\d,.]+\s*Cr)")
    issue_size_cr = parse_number(issue_size_txt) if issue_size_txt else float("nan")

    # Subscription multiple
    sub_txt = grab(r"Subscribed\s*\|\s*\|\s*\|?\s*([\d,.]+×)")
    total_sub = parse_number(sub_txt) if sub_txt else float("nan")

    # Category-wise breakdown (informational)
    qib_txt = grab(r"Institutions \(QIB\)\s*\|\s*\|\s*([\d,.]+×)")
    nii_txt = grab(r"Above ₹2 lakh \(NII\)\s*\|\s*\|\s*([\d,.]+×)")
    retail_txt = grab(r"retail\s*([\d,.]+×)")

    # P/E (informational)
    pe_txt = grab(r"P/E\s*\|\s*\|\s*\|?\s*([\d,.]+×)")
    pe_ratio = parse_number(pe_txt) if pe_txt else float("nan")

    # Reported live market GMP median
    gmp_txt = grab(r"unofficial grey market quote:\s*\|\s*([−\-]?₹[\d,.]+|₹[−\-]?[\d,.]+|—)")
    if gmp_txt is None:
        gmp_txt = grab(r"GMP, unofficial\s*\|\s*\|\s*\|?\s*([−\-]?₹[\d,.]+|₹[−\-]?[\d,.]+)")
    market_gmp_rs = float("nan")
    if gmp_txt and gmp_txt != "—":
        market_gmp_rs = parse_number(gmp_txt)

    # Tracker range and count
    range_match = re.search(
        r"with\s+(\d+)\s+trackers?\s+between\s+([−\-]?₹[\d,.]+)\s+and\s+([−\-]?₹[\d,.]+)",
        plain,
        flags=re.I,
    )
    if range_match:
        tracker_count = int(range_match.group(1))
        tracker_range = f"{range_match.group(2)}–{range_match.group(3)}"
    else:
        m_cnt = re.search(r"(\d+)\s+trackers?\s+", plain, flags=re.I)
        tracker_count = int(m_cnt.group(1)) if m_cnt else None
        tracker_range = None

    market_gmp_pct = (
        round((market_gmp_rs / issue_price) * 100.0, 2)
        if (not math.isnan(market_gmp_rs) and not math.isnan(issue_price) and issue_price > 0)
        else float("nan")
    )

    return {
        "ipo_name": name,
        "slug": slug,
        "url": url,
        "status": status,
        "ipo_type": ipo_type,
        "issue_price": issue_price,
        "price_band": price_band_txt or "",
        "issue_size_cr": issue_size_cr,
        "total_sub": total_sub,
        "sub_source": "gmptoday.in",
        "qib_sub": parse_number(qib_txt) if qib_txt else float("nan"),
        "nii_sub": parse_number(nii_txt) if nii_txt else float("nan"),
        "retail_sub": parse_number(retail_txt) if retail_txt else float("nan"),
        "pe_ratio": pe_ratio,
        "market_gmp_rs": market_gmp_rs,
        "market_gmp_pct": market_gmp_pct,
        "tracker_count": tracker_count,
        "tracker_range": tracker_range or "",
    }


def fetch_ipoji_subscriptions() -> dict[str, dict[str, float]]:
    """Fetch fresher live subscription multiples from ipoji.com/ipo-gmp."""
    subs: dict[str, dict[str, float]] = {}
    try:
        raw_html = fetch_text(IPOJI_GMP_URL, timeout=15)
    except (urllib.error.URLError, TimeoutError, OSError):
        return subs

    tables = re.findall(r"<table[^>]*>.*?</table>", raw_html, flags=re.S | re.I)
    for table in tables[:3]:
        rows = re.findall(r"<tr[^>]*>(.*?)</tr>", table, flags=re.S | re.I)
        if not rows:
            continue
        headers = [
            re.sub(r"\s+", " ", html_lib.unescape(re.sub(r"<[^>]+>", " ", c))).strip().lower()
            for c in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", rows[0], flags=re.S | re.I)
        ]
        sub_idx = next((i for i, h in enumerate(headers) if "total subscribed" in h or h == "subscription"), None)
        retail_idx = next((i for i, h in enumerate(headers) if "retail subscribed" in h), None)
        if sub_idx is None:
            continue

        for row in rows[1:]:
            cells = [
                re.sub(r"\s+", " ", html_lib.unescape(re.sub(r"<[^>]+>", " ", c))).strip()
                for c in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", row, flags=re.S | re.I)
            ]
            if len(cells) <= sub_idx:
                continue
            ipo_label = re.split(r"\b(Mainboard|NSE SME|BSE SME|InvIT)\b", cells[0], maxsplit=1)[0]
            key = normalize_name(ipo_label)
            total_val = parse_number(cells[sub_idx])
            retail_val = parse_number(cells[retail_idx]) if retail_idx is not None and len(cells) > retail_idx else float("nan")
            if key and not math.isnan(total_val):
                subs[key] = {"total_sub": total_val, "retail_sub": retail_val}
    return subs


def _extract_section_hints(section_html: str, status: str) -> list[dict[str, Any]]:
    """Extract slug, clean name, type (SME/Mainboard), and price hint from homepage section."""
    hints: list[dict[str, Any]] = []
    seen: set[str] = set()
    for slug, inner in re.findall(r'<a[^>]*href="(/ipo/[^"#]+/)"[^>]*>(.*?)</a>', section_html, flags=re.S | re.I):
        if slug in seen:
            continue
        seen.add(slug)
        txt = re.sub(r"\s+", " ", html_lib.unescape(re.sub(r"<[^>]+>", " ", inner))).strip()
        m_type = re.search(r"\b(Mainboard|SME)\b", txt)
        hint_type = m_type.group(1) if m_type else ""
        hint_name = txt[: m_type.start()].strip() if m_type else ""
        m_price = re.search(r"₹([\d,]+(?:\.\d+)?)", txt)
        hint_price = float(m_price.group(1).replace(",", "")) if m_price else float("nan")
        hints.append(
            {
                "slug": slug,
                "status": status,
                "hint_name": hint_name,
                "hint_type": hint_type,
                "hint_price": hint_price,
            }
        )
    return hints


def fetch_active_ipos(include_closed: bool = False) -> tuple[list[dict[str, Any]], str]:
    """Fetch currently active (and optionally recently closed) Indian IPOs."""
    home_html = fetch_text(GMPTODAY_HOME_URL, timeout=20)
    plain_home = _strip_tags_to_pipe(home_html)
    upd_match = re.search(r"Updated\s*\|?\s*([^\|]{4,35}IST)", plain_home, flags=re.I)
    updated_label = upd_match.group(1).strip() if upd_match else "unknown time"

    targets: list[dict[str, Any]] = []
    seen_slugs: set[str] = set()

    m_open = re.search(r"Open now(.*?)Recently closed", home_html, flags=re.S | re.I)
    if m_open:
        for item in _extract_section_hints(m_open.group(1), "Open"):
            if item["slug"] not in seen_slugs:
                seen_slugs.add(item["slug"])
                targets.append(item)

    if include_closed:
        m_closed = re.search(r"Recently closed(.*?)What happens next", home_html, flags=re.S | re.I)
        if m_closed:
            for item in _extract_section_hints(m_closed.group(1), "Closed"):
                if item["slug"] not in seen_slugs:
                    seen_slugs.add(item["slug"])
                    targets.append(item)

    if not targets:
        return [], updated_label

    # Fetch detail pages and ipoji subscription cross-check in parallel
    results_by_slug: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        ipoji_future = pool.submit(fetch_ipoji_subscriptions)
        detail_futures = {
            pool.submit(
                _parse_gmptoday_detail,
                t["slug"],
                t["status"],
                t["hint_name"],
                t["hint_type"],
                t["hint_price"],
            ): t["slug"]
            for t in targets
        }
        for fut in as_completed(detail_futures):
            rec = fut.result()
            if rec is not None:
                results_by_slug[detail_futures[fut]] = rec
        ipoji_subs = ipoji_future.result()

    # Preserve homepage order and apply fresher subscription figures where available
    records: list[dict[str, Any]] = []
    for t in targets:
        rec = results_by_slug.get(t["slug"])
        if rec is None:
            continue
        # Skip InvITs / missing price rows since training set is equity IPOs
        if "invit" in rec["ipo_name"].lower():
            continue
        if math.isnan(rec["issue_price"]) or rec["issue_price"] <= 0:
            continue

        norm_key = normalize_name(rec["ipo_name"])
        ipoji_hit = ipoji_subs.get(norm_key)
        if ipoji_hit is None:
            # Prefix fallback when one site includes "Ltd" or extra words
            for k, v in ipoji_subs.items():
                if norm_key and k and (norm_key in k or k in norm_key):
                    ipoji_hit = v
                    break

        if ipoji_hit is not None:
            gmpt_sub = rec["total_sub"]
            if math.isnan(gmpt_sub) or ipoji_hit["total_sub"] > gmpt_sub:
                rec["total_sub"] = ipoji_hit["total_sub"]
                rec["sub_source"] = "ipoji.com"
                if not math.isnan(ipoji_hit["retail_sub"]):
                    rec["retail_sub"] = ipoji_hit["retail_sub"]

        records.append(rec)

    return records, updated_label


def predict_live_ipos(artifact: dict[str, Any], records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Run GMP% and listing-gain% predictions for each live IPO record."""
    if not records:
        return []

    df = pd.DataFrame(records)
    X = engineer_features(df)

    gmp_art = artifact["gmp_model"]
    list_art = artifact["listing_model"]

    pred_gmp_pcts = gmp_art["pipeline"].predict(X)
    pred_list_pcts = list_art["pipeline"].predict(X)

    enriched: list[dict[str, Any]] = []
    for rec, g_pct, l_pct in zip(records, pred_gmp_pcts, pred_list_pcts):
        row = dict(rec)
        price = float(row["issue_price"])
        low_off, high_off = gmp_art["segment_bounds_80"][row["ipo_type"]]

        g_pct = float(g_pct)
        l_pct = float(l_pct)
        low_pct = g_pct + low_off
        high_pct = g_pct + high_off

        row["pred_gmp_pct"] = round(g_pct, 2)
        row["pred_gmp_rs"] = round(price * g_pct / 100.0, 2)
        row["pred_range_pct"] = [round(low_pct, 2), round(high_pct, 2)]
        row["pred_range_rs"] = [round(price * low_pct / 100.0, 2), round(price * high_pct / 100.0, 2)]
        row["pred_listing_gain_pct"] = round(l_pct, 2)
        row["est_listing_price_rs"] = round(price * (1.0 + l_pct / 100.0), 2)
        if not math.isnan(row["market_gmp_pct"]):
            row["diff_vs_market_pct"] = round(g_pct - row["market_gmp_pct"], 2)
        else:
            row["diff_vs_market_pct"] = None
        enriched.append(row)

    return enriched


def print_model_summary(artifact: dict[str, Any]) -> None:
    """Print historical dataset and chronological CV metrics."""
    gm = artifact["gmp_model"]
    lm = artifact["listing_model"]
    print(
        f"Training data : {artifact['n_samples']} real Indian IPOs "
        f"({artifact['n_mainboard']} Mainboard, {artifact['n_sme']} SME | "
        f"{artifact['date_min']} to {artifact['date_max']})"
    )
    print(f"Best GMP model: {gm['best_model_name']} (TimeSeriesSplit(5))")
    print(f"  {'Model':<18} {'MAE (%)':>8} {'RMSE (%)':>9} {'R2':>7} {'Dir Acc':>9}")
    print("  " + "-" * 55)
    for m in gm["metrics"]:
        star = " *" if m["model"] == gm["best_model_name"] else ""
        print(
            f"  {m['model']:<18} {m['mae_pct']:>8.2f} {m['rmse_pct']:>9.2f} "
            f"{m['r2']:>7.3f} {m['direction_acc_pct']:>8.1f}%{star}"
        )
    print(
        f"  Segment MAE   : Mainboard {gm['segment_mae']['Mainboard']:.2f}% | "
        f"SME {gm['segment_mae']['SME']:.2f}%"
    )
    print(
        f"Listing model : {lm['best_model_name']} "
        f"(MAE {lm['metrics'][0]['mae_pct']:.2f}%, R2 {lm['metrics'][0]['r2']:.3f}, "
        f"Dir Acc {lm['metrics'][0]['direction_acc_pct']:.1f}%)"
    )


def _fmt_rs(val: float | None) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "—"
    return f"Rs.{val:+.1f}" if val != 0 else "Rs.0.0"


def print_live_predictions(rows: list[dict[str, Any]], updated_label: str) -> None:
    """Display active IPO predictions alongside live reported market GMP."""
    if not rows:
        print("\nNo active Indian IPOs found right now.")
        return

    print(f"\nLive Indian IPO GMP Predictions (gmptoday.in updated: {updated_label})")
    print("-" * 114)
    print(
        f"{'IPO Name':<26} {'Type':<9} {'Status':<6} {'Price':>6} {'Size(Cr)':>9} "
        f"{'Sub':>8}  {'Pred GMP':>16}  {'Mkt GMP':>15}  {'Pred List':>9}"
    )
    print("-" * 114)

    for r in rows:
        sub_str = f"{r['total_sub']:.2f}x" if not math.isnan(r["total_sub"]) else "—"
        sub_flag = "*" if r["sub_source"] == "ipoji.com" else ""
        size_str = f"{r['issue_size_cr']:.1f}" if not math.isnan(r["issue_size_cr"]) else "—"
        pred_gmp_str = f"{r['pred_gmp_pct']:+.1f}% ({_fmt_rs(r['pred_gmp_rs'])})"
        if not math.isnan(r["market_gmp_pct"]):
            mkt_gmp_str = f"{r['market_gmp_pct']:+.1f}% ({_fmt_rs(r['market_gmp_rs'])})"
        else:
            mkt_gmp_str = "—"
        list_str = f"{r['pred_listing_gain_pct']:+.1f}%"
        print(
            f"{r['ipo_name'][:25]:<26} {r['ipo_type']:<9} {r['status']:<6} "
            f"{r['issue_price']:>6.0f} {size_str:>9} {(sub_str + sub_flag):>8}  "
            f"{pred_gmp_str:>16}  {mkt_gmp_str:>15}  {list_str:>9}"
        )

    print("-" * 114)
    if any(r["sub_source"] == "ipoji.com" for r in rows):
        print("* Fresher live subscription figure pulled from ipoji.com/ipo-gmp.")

    print("\nDetailed breakdown:")
    for r in rows:
        low_rs, high_rs = r["pred_range_rs"]
        low_pct, high_pct = r["pred_range_pct"]
        print(f"\n  {r['ipo_name']} [{r['ipo_type']} | {r['status']}]")
        print(f"    Price Band      : {r['price_band'] or ('Rs.' + str(int(r['issue_price'])))}  |  Issue Size: Rs.{r['issue_size_cr']:.2f} Cr  |  Sub: {r['total_sub']:.2f}x ({r['sub_source']})")
        print(
            f"    Predicted GMP   : {r['pred_gmp_pct']:+.2f}% ({_fmt_rs(r['pred_gmp_rs'])})  "
            f"[80% range: {low_pct:+.1f}% to {high_pct:+.1f}% | Rs.{low_rs:+.1f} to Rs.{high_rs:+.1f}]"
        )
        if not math.isnan(r["market_gmp_pct"]):
            extra = ""
            if r["tracker_range"]:
                extra = f" | {r['tracker_count']} trackers: {r['tracker_range']}"
            elif r["tracker_count"]:
                extra = f" | {r['tracker_count']} trackers"
            print(
                f"    Live Market GMP : {r['market_gmp_pct']:+.2f}% ({_fmt_rs(r['market_gmp_rs'])}){extra}  "
                f"| Model - Market: {r['diff_vs_market_pct']:+.1f} pts"
            )
        print(
            f"    Est. Listing    : {r['pred_listing_gain_pct']:+.2f}%  "
            f"(Rs.{r['est_listing_price_rs']:.2f} vs issue Rs.{r['issue_price']:.0f})"
        )
        if r["status"] == "Open":
            print(
                "    Caution         : Bidding is still open — final Day-3 subscription is often much higher "
                "than mid-issue subscription, so this prediction reflects current demand only."
            )

    print(
        "\nDisclaimer: GMP is unofficial, unregulated, and volatile. "
        "Model estimates are for informational/educational use only."
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict real GMP for currently active Indian IPOs.")
    parser.add_argument("--include-closed", action="store_true", help="Also predict for recently closed (pre-listing) IPOs.")
    parser.add_argument("--refresh-data", action="store_true", help="Re-download the real historical IPO CSV.")
    parser.add_argument("--retrain", action="store_true", help="Force retraining even if a cached model exists.")
    parser.add_argument("--save-csv", type=Path, default=None, help="Save live predictions table to CSV.")
    parser.add_argument("--json", action="store_true", help="Print structured JSON output.")
    parser.add_argument("--no-live", action="store_true", help="Only train/evaluate the real historical model.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    # Load or train model on real historical Indian IPO data
    if args.refresh_data or args.retrain or not DEFAULT_MODEL_PATH.exists():
        hist_df = load_historical_data(DEFAULT_CACHE_PATH, refresh=args.refresh_data)
        artifact = train_models(hist_df)
        DEFAULT_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(artifact, DEFAULT_MODEL_PATH)
    else:
        artifact = joblib.load(DEFAULT_MODEL_PATH)

    if args.no_live:
        if args.json:
            payload = {k: v for k, v in artifact.items() if k not in ("gmp_model", "listing_model")}
            payload["gmp_model_metrics"] = artifact["gmp_model"]["metrics"]
            payload["gmp_best_model"] = artifact["gmp_model"]["best_model_name"]
            payload["listing_model_metrics"] = artifact["listing_model"]["metrics"]
            print(json.dumps(payload, indent=2))
        else:
            print_model_summary(artifact)
        return 0

    try:
        active_records, updated_label = fetch_active_ipos(include_closed=args.include_closed)
    except Exception as exc:
        print(f"Error fetching live active IPOs: {exc}", file=sys.stderr)
        return 1

    predictions = predict_live_ipos(artifact, active_records)

    if args.save_csv is not None and predictions:
        args.save_csv.parent.mkdir(parents=True, exist_ok=True)
        out_df = pd.DataFrame(predictions)
        out_df.to_csv(args.save_csv, index=False)

    if args.json:
        out = {
            "source_updated": updated_label,
            "model_summary": {
                "n_samples": artifact["n_samples"],
                "date_range": [artifact["date_min"], artifact["date_max"]],
                "best_gmp_model": artifact["gmp_model"]["best_model_name"],
                "gmp_mae_pct": artifact["gmp_model"]["metrics"][0]["mae_pct"],
                "gmp_r2": artifact["gmp_model"]["metrics"][0]["r2"],
                "gmp_direction_acc_pct": artifact["gmp_model"]["metrics"][0]["direction_acc_pct"],
            },
            "predictions": predictions,
        }
        print(json.dumps(out, indent=2, ensure_ascii=False))
    else:
        print_model_summary(artifact)
        print_live_predictions(predictions, updated_label)
        if args.save_csv is not None and predictions:
            print(f"\nSaved live predictions to: {args.save_csv}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
