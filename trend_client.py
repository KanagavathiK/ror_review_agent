"""
trend_client.py
Fetches per-transaction trend data from:
  /get_trend?stream=<stream>&transactionname=<name>&limitnumber=<n>&graphtype=line

Response JSON format:
  [{"reportName": "26.0_Build109", "avgrt": 200.78}, ...]
  (ordered newest → oldest)

Provides statistical analysis to determine whether the latest build represents
a confirmed regression vs. a one-off anomaly.
"""

import statistics
from typing import Optional

import requests

from config import DASHBOARD_BASE_URL, REQUEST_TIMEOUT, STREAM, TREND_LIMIT


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def fetch_and_analyze_trend(
    transaction_name: str,
    stream: str = STREAM,
    limit: int = TREND_LIMIT,
) -> dict:
    """
    Fetches trend data for *transaction_name* and returns a statistical analysis.

    Returns:
        {
          "transaction": str,
          "current_build": str,
          "current_rt": float,
          "historical_mean": float,       # mean of previous builds
          "historical_stdev": float,
          "z_score": float,               # how many stdevs above/below historical mean
          "pct_change_from_historical": float,
          "trend_direction": str,         # "increasing" | "decreasing" | "stable"
          "is_confirmed_regression": bool,# True only when statistically significant AND >threshold
          "data_points": int,
          "recent_builds": list[dict],    # last 5 builds for display
          "all_builds": list[dict],
        }
    """
    url = f"{DASHBOARD_BASE_URL}/get_trend"
    params = {
        "stream": stream,
        "transactionname": transaction_name,
        "limitnumber": limit,
        "graphtype": "line",
    }

    resp = requests.get(url, params=params, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    raw: list[dict] = resp.json()

    if not raw:
        return {
            "transaction": transaction_name,
            "error": "No trend data returned from server",
            "all_builds": [],
        }

    if len(raw) < 2:
        return {
            "transaction": transaction_name,
            "current_build": raw[0].get("reportName", ""),
            "current_rt": raw[0].get("avgrt"),
            "error": "Insufficient history for trend analysis (need ≥ 2 builds)",
            "all_builds": raw,
        }

    current = raw[0]
    historical = raw[1:]

    current_rt: float = current.get("avgrt", 0) or 0
    hist_rts: list[float] = [d["avgrt"] for d in historical if d.get("avgrt") is not None]

    if not hist_rts:
        return {
            "transaction": transaction_name,
            "current_build": current.get("reportName", ""),
            "current_rt": current_rt,
            "error": "No valid historical avgrt values",
            "all_builds": raw,
        }

    hist_mean = statistics.mean(hist_rts)
    hist_stdev = statistics.stdev(hist_rts) if len(hist_rts) > 1 else 0.0

    # Z-score: positive means current is slower than history
    z_score = (current_rt - hist_mean) / hist_stdev if hist_stdev > 0 else 0.0

    # Percentage change vs historical mean
    pct_change = ((current_rt - hist_mean) / hist_mean * 100) if hist_mean > 0 else 0.0

    # Linear trend direction over the most-recent 5 historical builds
    trend_direction = _compute_trend(hist_rts[:5], hist_mean)

    # Confirmed regression: statistically significant (|z| > 2) AND materially worse (>10%)
    is_confirmed_regression = (z_score > 2.0) and (pct_change > 10.0)

    return {
        "transaction": transaction_name,
        "current_build": current.get("reportName", ""),
        "current_rt": round(current_rt, 2),
        "historical_mean": round(hist_mean, 2),
        "historical_stdev": round(hist_stdev, 2),
        "z_score": round(z_score, 2),
        "pct_change_from_historical": round(pct_change, 2),
        "trend_direction": trend_direction,
        "is_confirmed_regression": is_confirmed_regression,
        "data_points": len(raw),
        "recent_builds": raw[:5],
        "all_builds": raw,
    }


def fetch_trends_for_flagged_transactions(
    transactions: list[dict],
    threshold_pct: float,
    stream: str = STREAM,
    limit: int = TREND_LIMIT,
) -> list[dict]:
    """
    Filters *transactions* by |diff_pct| > threshold_pct and fetches trend data for each.
    Returns list of trend analysis dicts.
    """
    results = []
    for tx in transactions:
        diff_pct = tx.get("diff_pct")
        if diff_pct is None:
            continue
        if abs(diff_pct) >= threshold_pct:
            try:
                trend = fetch_and_analyze_trend(tx["name"], stream=stream, limit=limit)
                trend["comparison_diff_pct"] = diff_pct
                results.append(trend)
            except Exception as exc:
                results.append(
                    {
                        "transaction": tx["name"],
                        "comparison_diff_pct": diff_pct,
                        "error": str(exc),
                    }
                )
    return results


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _compute_trend(recent_rts: list[float], hist_mean: float) -> str:
    """
    Returns 'increasing', 'decreasing', or 'stable' based on linear regression
    slope over *recent_rts* (newest-first order, so we reverse for chronological).
    """
    if len(recent_rts) < 3:
        return "stable"

    # Reverse so index 0 = oldest, making slope sign intuitive (positive = worsening)
    chronological = list(reversed(recent_rts))
    n = len(chronological)
    x_mean = (n - 1) / 2.0
    y_mean = statistics.mean(chronological)

    numerator = sum((i - x_mean) * (y - y_mean) for i, y in enumerate(chronological))
    denominator = sum((i - x_mean) ** 2 for i in range(n))
    slope = numerator / denominator if denominator != 0 else 0.0

    # Normalise slope relative to historical mean to get a percentage-per-build rate
    rel_slope = slope / hist_mean if hist_mean > 0 else 0.0

    if rel_slope > 0.02:
        return "increasing"   # response time trending worse
    if rel_slope < -0.02:
        return "decreasing"   # response time improving
    return "stable"
