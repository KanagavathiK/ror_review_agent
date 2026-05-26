"""
scraper.py
Fetches and parses the ROR comparison dashboard HTML page at:
  /get_report_comparison2?stream=<stream>&reports=<baseline>,<run1>

Returns structured data: observations, transactions, HPS/throughput/error metrics,
and server metrics (CPU, memory, JVM).
"""

import re
from urllib.parse import urlparse, parse_qs
from typing import Optional

import requests
from bs4 import BeautifulSoup

from config import REQUEST_TIMEOUT


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def fetch_comparison_report(url: str) -> dict:
    """
    Fetch and parse a comparison report page.

    Returns:
        {
          "baseline_name": str,
          "run1_name": str,
          "observations": {"positive": [...], "negative": [...]},
          "hps_metrics": {"hits_sec": {...}, "throughput_kbs": {...}, "error_pct": {...}},
          "transactions": [{"name", "baseline_rt", "run1_rt", "diff", "diff_pct"}, ...],
          "server_metrics": {"cpu": {...}, "memory": {...}, "jvm": {...}},
        }
    """
    resp = requests.get(url, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")

    baseline_name, run1_name = _extract_report_names(url)

    return {
        "baseline_name": baseline_name,
        "run1_name": run1_name,
        "observations": _parse_observations(soup),
        "hps_metrics": _parse_hps_metrics(soup),
        "transactions": _parse_transaction_table(soup),
        "server_metrics": _parse_server_metrics(soup),
    }


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _extract_report_names(url: str) -> tuple[str, str]:
    qs = parse_qs(urlparse(url).query)
    reports_param = qs.get("reports", [""])[0]
    parts = [p.strip() for p in reports_param.split(",")]
    baseline = parts[0] if len(parts) > 0 else ""
    run1 = parts[1] if len(parts) > 1 else ""
    return baseline, run1


def _parse_observations(soup: BeautifulSoup) -> dict:
    """Extract positive and negative outcomes from the Observations section."""
    text = soup.get_text(separator="\n")

    pos_text = ""
    neg_text = ""

    pos_match = re.search(
        r"Positive Outcomes?\s*[:\-]?(.*?)(?:Negative Outcomes?\s*[:\-]?|$)",
        text,
        re.DOTALL | re.IGNORECASE,
    )
    neg_match = re.search(
        r"Negative Outcomes?\s*[:\-]?(.*?)(?:Client Metrics|Server Metrics|\n{4,}|$)",
        text,
        re.DOTALL | re.IGNORECASE,
    )

    if pos_match:
        pos_text = pos_match.group(1).strip()
    if neg_match:
        neg_text = neg_match.group(1).strip()

    def _split_bullets(raw: str) -> list[str]:
        lines = [ln.strip() for ln in re.split(r"\n|(?<=[a-z])(?=[A-Z])", raw) if ln.strip()]
        # Drop very short or header-like lines
        return [ln for ln in lines if len(ln) > 10]

    return {
        "positive": _split_bullets(pos_text),
        "negative": _split_bullets(neg_text),
    }


def _safe_float(value: str) -> Optional[float]:
    try:
        return float(value.replace("%", "").replace(",", "").strip())
    except (ValueError, AttributeError):
        return None


def _parse_hps_metrics(soup: BeautifulSoup) -> dict:
    """
    Extracts the HPS / Throughput / Error % summary table.
    Expected columns: metric | baseline | run1 | diff | diff%
    """
    result = {}
    metric_keywords = {
        "hits": "hits_sec",
        "throughput": "throughput_kbs",
        "error": "error_pct",
    }

    for table in soup.find_all("table"):
        rows = table.find_all("tr")
        for row in rows:
            cells = [td.get_text(strip=True) for td in row.find_all(["td", "th"])]
            if len(cells) < 2:
                continue
            label = cells[0].lower()
            for kw, key in metric_keywords.items():
                if kw in label and key not in result:
                    result[key] = {
                        "baseline": _safe_float(cells[1]) if len(cells) > 1 else None,
                        "run1": _safe_float(cells[2]) if len(cells) > 2 else None,
                        "diff": _safe_float(cells[3]) if len(cells) > 3 else None,
                        "diff_pct": _safe_float(cells[4]) if len(cells) > 4 else None,
                    }
    return result


def _parse_transaction_table(soup: BeautifulSoup) -> list[dict]:
    """
    Finds the main transaction response time comparison table and parses all rows.

    Header pattern: # | Transaction Name | Baseline-count | Baseline-RT |
                    Run1-count | Run1-RT | diff | diff%
    """
    transactions = []

    for table in soup.find_all("table"):
        header_cells = table.find("tr")
        if not header_cells:
            continue

        headers = [th.get_text(strip=True).lower() for th in header_cells.find_all(["th", "td"])]
        header_joined = " ".join(headers)

        # Identify the transaction table by key header names
        if "transaction name" not in header_joined or "response time" not in header_joined:
            continue

        # Map column indices
        col = {}
        for i, h in enumerate(headers):
            if "transaction name" in h:
                col["name"] = i
            elif "baseline" in h and "response" in h:
                col["baseline_rt"] = i
            elif "baseline" in h and "count" in h:
                col["baseline_count"] = i
            elif ("run1" in h or "run 1" in h) and "response" in h:
                col["run1_rt"] = i
            elif ("run1" in h or "run 1" in h) and "count" in h:
                col["run1_count"] = i
            elif h.strip() == "diff":
                col["diff"] = i
            elif "diff" in h and "%" in h:
                col["diff_pct"] = i

        if "name" not in col:
            continue

        for row in table.find_all("tr")[1:]:  # skip header row
            cells = [td.get_text(strip=True) for td in row.find_all(["td", "th"])]
            if not cells or len(cells) < len(col):
                continue

            name = cells[col["name"]] if col.get("name") is not None and col["name"] < len(cells) else ""
            if not name:
                continue

            transactions.append(
                {
                    "name": name,
                    "baseline_rt": _safe_float(cells[col["baseline_rt"]]) if "baseline_rt" in col and col["baseline_rt"] < len(cells) else None,
                    "baseline_count": _safe_float(cells[col["baseline_count"]]) if "baseline_count" in col and col["baseline_count"] < len(cells) else None,
                    "run1_rt": _safe_float(cells[col["run1_rt"]]) if "run1_rt" in col and col["run1_rt"] < len(cells) else None,
                    "run1_count": _safe_float(cells[col["run1_count"]]) if "run1_count" in col and col["run1_count"] < len(cells) else None,
                    "diff": _safe_float(cells[col["diff"]]) if "diff" in col and col["diff"] < len(cells) else None,
                    "diff_pct": _safe_float(cells[col["diff_pct"]]) if "diff_pct" in col and col["diff_pct"] < len(cells) else None,
                }
            )

        break  # Found and processed the transaction table; stop scanning

    return transactions


def _parse_server_metrics(soup: BeautifulSoup) -> dict:
    """
    Extracts server-side metrics: CPU, memory (from nmon table) and JVM metrics.
    """
    cpu = {}
    memory = {}
    jvm = {}

    cpu_keys = {"usercpu", "syscpu", "waitcpu", "idlecpu", "runqueue"}
    mem_keys = {"freemem"}
    jvm_keys = {"gc-throughut", "gc-throughput", "younggc", "fullgc", "totalgarbage"}

    for table in soup.find_all("table"):
        for row in table.find_all("tr"):
            cells = [td.get_text(strip=True) for td in row.find_all(["td", "th"])]
            if len(cells) < 2:
                continue

            label = cells[0].lower().replace("-", "").replace("_", "").replace(" ", "")

            if any(k.replace("-", "") in label for k in cpu_keys):
                cpu[cells[0]] = {
                    "baseline": _safe_float(cells[1]) if len(cells) > 1 else None,
                    "run1": _safe_float(cells[2]) if len(cells) > 2 else None,
                    "diff": _safe_float(cells[3]) if len(cells) > 3 else None,
                    "diff_pct": _safe_float(cells[4]) if len(cells) > 4 else None,
                }
            elif any(k.replace("-", "") in label for k in mem_keys):
                memory[cells[0]] = {
                    "baseline": _safe_float(cells[1]) if len(cells) > 1 else None,
                    "run1": _safe_float(cells[2]) if len(cells) > 2 else None,
                    "diff": _safe_float(cells[3]) if len(cells) > 3 else None,
                    "diff_pct": _safe_float(cells[4]) if len(cells) > 4 else None,
                }
            elif any(k.replace("-", "") in label for k in jvm_keys):
                jvm[cells[0]] = {
                    "baseline": _safe_float(cells[1]) if len(cells) > 1 else None,
                    "run1": _safe_float(cells[2]) if len(cells) > 2 else None,
                }

    return {"cpu": cpu, "memory": memory, "jvm": jvm}
