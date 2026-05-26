"""
agent.py
ROR test-run review agent using a direct pipeline approach.

Instead of a ReAct tool-calling loop (which inflates token usage), the agent:
  1. Fetches the comparison report in Python  (scraper)
  2. Fetches trend data for every flagged transaction  (trend_client)
  3. Builds a compact plain-text summary  (< 3 000 tokens)
  4. Sends ONE LLM request -> final verdict

This stays well within the 8 000-token limit of GitHub Models gpt-4o.
"""

import warnings
from typing import Optional

import httpx
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from config import (
    COPILOT_BASE_URL,
    COPILOT_MODEL,
    DEGRADATION_THRESHOLD_PCT,
    GITHUB_TOKEN,
    STREAM,
    TREND_LIMIT,
)
from scraper import fetch_comparison_report as _scrape
from trend_client import fetch_and_analyze_trend as _trend


# ---------------------------------------------------------------------------
# LLM factory  (SSL verification disabled for corporate proxy compatibility)
# ---------------------------------------------------------------------------

def _build_llm() -> ChatOpenAI:
    warnings.filterwarnings("ignore", category=Warning)
    return ChatOpenAI(
        model=COPILOT_MODEL,
        api_key=GITHUB_TOKEN,
        base_url=COPILOT_BASE_URL,
        temperature=0,
        http_client=httpx.Client(verify=False),
        http_async_client=httpx.AsyncClient(verify=False),
    )


# ---------------------------------------------------------------------------
# Compact text summary builder
# ---------------------------------------------------------------------------

def _fmt_pct(val: Optional[float]) -> str:
    if val is None:
        return "?"
    sign = "+" if val >= 0 else ""
    return f"{sign}{val:.1f}%"


def _build_summary(report: dict, flagged: list, trends: list) -> str:
    """Renders a concise, human-readable summary for the LLM prompt."""
    lines = []

    lines.append(f"BASELINE : {report.get('baseline_name', 'N/A')}")
    lines.append(f"RUN1     : {report.get('run1_name', 'N/A')}")
    lines.append("")

    # Dashboard observations
    obs = report.get("observations", {})
    if obs.get("positive"):
        lines.append("DASHBOARD POSITIVE OUTCOMES:")
        for o in obs["positive"]:
            lines.append(f"  + {o}")
    if obs.get("negative"):
        lines.append("DASHBOARD NEGATIVE OUTCOMES:")
        for o in obs["negative"]:
            lines.append(f"  - {o}")
    lines.append("")

    # HPS / throughput / error
    hps = report.get("hps_metrics", {})
    lines.append("SUMMARY METRICS  (baseline -> run1 | diff%)")
    for key, label in [("hits_sec", "Hits/sec"), ("throughput_kbs", "Throughput KB/s"), ("error_pct", "Error %")]:
        m = hps.get(key, {})
        if m:
            lines.append(
                f"  {label:20s}: {m.get('baseline','?')} -> {m.get('run1','?')}  "
                f"({_fmt_pct(m.get('diff_pct'))})"
            )
    lines.append("")

    # Server metrics
    srvr = report.get("server_metrics", {})
    mem  = srvr.get("memory", {})
    cpu  = srvr.get("cpu", {})
    jvm  = srvr.get("jvm", {})
    if mem or cpu or jvm:
        lines.append("SERVER METRICS  (baseline -> run1 | diff%)")
        for name, vals in mem.items():
            lines.append(
                f"  Memory {name:15s}: {vals.get('baseline','?')} -> {vals.get('run1','?')}  "
                f"({_fmt_pct(vals.get('diff_pct'))})"
            )
        for name, vals in cpu.items():
            lines.append(
                f"  CPU    {name:15s}: {vals.get('baseline','?')} -> {vals.get('run1','?')}  "
                f"({_fmt_pct(vals.get('diff_pct'))})"
            )
        for name, vals in jvm.items():
            lines.append(
                f"  JVM    {name:15s}: {vals.get('baseline','?')} -> {vals.get('run1','?')}"
            )
        lines.append("")

    # Flagged transactions with trend
    total_tx = report.get("all_transaction_count", len(report.get("transactions", [])))
    lines.append(
        f"TRANSACTIONS  total={total_tx}  flagged(|diff%|>={DEGRADATION_THRESHOLD_PCT}%)={len(flagged)}"
    )
    if not flagged:
        lines.append("  All transactions within acceptable threshold.")
    else:
        trend_map = {t["transaction"]: t for t in trends}
        for tx in flagged:
            name = tx["name"]
            bl   = tx.get("baseline_rt", "?")
            r1   = tx.get("run1_rt", "?")
            dp   = tx.get("diff_pct", 0)
            arrow = "^" if (dp or 0) > 0 else "v"
            line = f"  {arrow} {name}: {bl}ms -> {r1}ms  ({_fmt_pct(dp)})"
            tr = trend_map.get(name)
            if tr and "error" not in tr:
                line += (
                    f"  | hist_mean={tr.get('historical_mean')}ms"
                    f"  z={tr.get('z_score')}"
                    f"  trend={tr.get('trend_direction')}"
                    f"  confirmed={tr.get('is_confirmed_regression')}"
                )
            lines.append(line)

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# System prompt  (kept short to save tokens)
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    f"You are a performance engineering analyst for CollabNet TeamForge ROR tests.\n"
    f"Given a structured comparison summary, determine if degradation is a confirmed regression or normal variation.\n\n"
    f"Rules:\n"
    f"- z_score > 2 AND confirmed=True -> real regression\n"
    f"- trend=increasing -> sustained degradation\n"
    f"- trend=stable AND isolated spike -> likely transient anomaly\n"
    f"- Weight server memory/CPU impact alongside transaction RT\n"
    f"- Dashboard Negative Outcomes are a strong signal\n\n"
    f"End your response with exactly ONE verdict line:\n"
    f"  VERDICT: PASS - COMPARABLE\n"
    f"  VERDICT: PASS WITH WARNINGS  |  Watch: <items>\n"
    f"  VERDICT: FAIL - DEGRADATION CONFIRMED  |  Affected: <items>\n"
    f"  VERDICT: FAIL - CRITICAL  |  Affected: <items>\n\n"
    f"Cite specific numbers. Keep analysis under 300 words."
)


# ---------------------------------------------------------------------------
# Main analysis pipeline
# ---------------------------------------------------------------------------

def run_analysis(url: str, stream: str = STREAM, verbose: bool = False) -> str:
    """
    Full ROR review pipeline:
    1. Scrape comparison report
    2. Filter flagged transactions
    3. Fetch trend data for each flagged transaction
    4. Build compact text summary
    5. Single LLM call -> verdict
    """
    # Step 1: Scrape
    if verbose:
        print("[1/4] Fetching comparison report...")
    report = _scrape(url)
    report["all_transaction_count"] = len(report.get("transactions", []))

    all_tx = report.get("transactions", [])
    flagged = [
        t for t in all_tx
        if t.get("diff_pct") is not None and abs(t["diff_pct"]) >= DEGRADATION_THRESHOLD_PCT
    ]
    flagged.sort(key=lambda t: abs(t.get("diff_pct") or 0), reverse=True)
    flagged = flagged[:20]  # cap to keep prompt compact

    if verbose:
        print(f"    {len(all_tx)} transactions, {len(flagged)} flagged (>={DEGRADATION_THRESHOLD_PCT}%)")

    # Step 2: Fetch trends
    if verbose:
        print(f"[2/4] Fetching trend data for {len(flagged)} flagged transactions...")
    trends = []
    for tx in flagged:
        try:
            tr = _trend(tx["name"], stream=stream, limit=TREND_LIMIT)
            trends.append(tr)
            if verbose:
                print(f"    {tx['name'][:40]:40s}  z={tr.get('z_score'):6}  trend={tr.get('trend_direction')}  regression={tr.get('is_confirmed_regression')}")
        except Exception as exc:
            trends.append({"transaction": tx["name"], "error": str(exc)})

    # Step 3: Build summary
    if verbose:
        print("[3/4] Building summary...")
    summary = _build_summary(report, flagged, trends)

    if verbose:
        print("\n--- SUMMARY SENT TO LLM ---")
        print(summary)
        print("---------------------------\n")

    # Step 4: LLM verdict
    if verbose:
        print("[4/4] Requesting LLM verdict...")
    llm = _build_llm()
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=summary),
    ]
    response = llm.invoke(messages)
    return response.content
