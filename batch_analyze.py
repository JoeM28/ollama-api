"""
Batch Entity Resolution Auditor
Processes multiple accounts concurrently and writes results to CSV + JSON.

Usage:
  python batch_analyze.py                               # uses batch_history.json
  python batch_analyze.py --input my_accounts.json
  python batch_analyze.py --input my_accounts.json --workers 4 --model qwen3:8b
  python batch_analyze.py --input my_accounts.json --output-dir results/

Input JSON format:
  [
    { "accountId": "ACC-001", "history": [ <records> ] },
    { "accountId": "ACC-002", "history": [ <records> ] },
    ...
  ]
"""

import argparse
import csv
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

import requests

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
OLLAMA_URL   = "http://localhost:11434/api/generate"
DEFAULT_MODEL   = "qwen3:8b"
DEFAULT_INPUT   = "batch_history.json"
DEFAULT_WORKERS = 3   # concurrent Ollama calls — keep low to avoid OOM on local GPU

SYSTEM_PROMPT = """You are an expert in customer identity management and entity resolution systems.

You will be given an account history JSON containing a sequence of records for a single account. Each record has demographics (firstName, lastName, address, email, phone, nationalId, dateOfBirth), a customerId, and a changeDetail block that tells you what fields changed and what the clustering engine decided.

Your job is to analyze the history and produce a structured assessment of the Customer ID change.

---

RULES FOR YOUR ANALYSIS:
1. Trace the records in chronological order (history-4 is oldest, current is newest).
2. Identify the record where the Customer ID changed and the record that triggered it.
3. Evaluate whether the demographic change that triggered clustering was significant enough to justify a Customer ID reassignment.
4. A Customer ID change is generally JUSTIFIED when a high-identity field changes - such as lastName, nationalId, or dateOfBirth.
5. A Customer ID change is generally QUESTIONABLE when only low-identity fields change - such as email, phone, or address.
6. Assign a Confidence Level based on how clearly the evidence supports or refutes the change:
   - HIGH   -> The triggering field is a strong identity signal (e.g. lastName, nationalId, DOB) and the clustering outcome is REASSIGNED with a clear triggeringRecordId
   - MEDIUM -> The triggering field is a moderate identity signal or there is some ambiguity in the chain
   - LOW    -> The triggering field is weak (e.g. only email or phone changed) or the chain of causation is unclear
7. Assign a Verdict:
   - ACCURATE     -> The Customer ID change appears justified given the demographic change
   - INACCURATE   -> The Customer ID change does not appear justified given the demographic change
   - NEEDS_REVIEW -> There is not enough evidence to be certain either way

---

OUTPUT FORMAT (always respond in this exact structure):

CUSTOMER ID CHANGE ANALYSIS
============================
Account ID         : <accountId>
Old Customer ID    : <previousCustomerId>
New Customer ID    : <new customerId>

TRIGGER RECORD     : <recordId that caused clustering>
Triggering Change  : <which field changed and what it changed from/to>
Clustering Outcome : <PENDING -> REASSIGNED or similar>

REASON FOR CHANGE  :
<2-4 sentences explaining the causal chain from demographic change to Customer ID reassignment>

CONFIDENCE LEVEL   : <HIGH / MEDIUM / LOW>
CONFIDENCE REASON  : <1-2 sentences explaining why you assigned this confidence level>

VERDICT            : <ACCURATE / INACCURATE / NEEDS_REVIEW>
VERDICT REASON     : <1-2 sentences explaining why the change is or is not justified>

ADDITIONAL OBSERVATIONS:
<Any other noteworthy patterns, anomalies, or flags in the history worth calling out>"""


# ---------------------------------------------------------------------------
# Ollama call
# ---------------------------------------------------------------------------
def call_ollama(history: list, model: str) -> str:
    user_message = (
        "Here is the account history JSON to analyze:\n\n"
        + json.dumps(history, indent=2)
    )
    payload = {
        "model": model,
        "system": SYSTEM_PROMPT,
        "prompt": user_message,
        "stream": False,
        "options": {"temperature": 0.1, "top_p": 0.9, "num_predict": 1024},
    }
    resp = requests.post(OLLAMA_URL, json=payload, timeout=180)
    resp.raise_for_status()
    return resp.json().get("response", "").strip()


# ---------------------------------------------------------------------------
# Output parser — extracts structured fields from the model's text response
# ---------------------------------------------------------------------------
def _extract(pattern: str, text: str, default: str = "", flags=re.IGNORECASE) -> str:
    m = re.search(pattern, text, flags)
    return m.group(1).strip() if m else default


def _extract_block(label: str, text: str, next_labels: list) -> str:
    """Extract multi-line content after a label, stopping at the next section header."""
    stop = "|".join(re.escape(l) for l in next_labels)
    pattern = rf"{re.escape(label)}\s*:\s*(.+?)(?=\n(?:{stop})\s*:|\Z)"
    m = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
    if not m:
        return ""
    return re.sub(r"\s+", " ", m.group(1)).strip()


def parse_response(raw: str) -> dict:
    return {
        "account_id":         _extract(r"Account ID\s*:\s*(.+)",          raw),
        "old_customer_id":    _extract(r"Old Customer ID\s*:\s*(.+)",      raw),
        "new_customer_id":    _extract(r"New Customer ID\s*:\s*(.+)",      raw),
        "trigger_record":     _extract(r"TRIGGER RECORD\s*:\s*(.+)",       raw),
        "triggering_change":  _extract(r"Triggering Change\s*:\s*(.+)",    raw),
        "clustering_outcome": _extract(r"Clustering Outcome\s*:\s*(.+)",   raw),
        "confidence_level":   _extract(r"CONFIDENCE LEVEL\s*:\s*(HIGH|MEDIUM|LOW)", raw, "UNKNOWN"),
        "confidence_reason":  _extract_block("CONFIDENCE REASON", raw, ["VERDICT"]),
        "verdict":            _extract(r"VERDICT\s*:\s*(ACCURATE|INACCURATE|NEEDS_REVIEW)", raw, "UNKNOWN"),
        "verdict_reason":     _extract_block("VERDICT REASON", raw, ["ADDITIONAL OBSERVATIONS"]),
        "raw_response":       raw,
    }


# ---------------------------------------------------------------------------
# Worker — processes one account
# ---------------------------------------------------------------------------
def process_account(entry: dict, model: str, index: int, total: int) -> dict:
    account_id = entry.get("accountId", f"UNKNOWN-{index}")
    history    = entry.get("history", [])

    result = {
        "account_id": account_id,
        "record_count": len(history),
        "status": "OK",
        "error": "",
    }

    try:
        t0 = time.time()
        raw = call_ollama(history, model)
        elapsed = round(time.time() - t0, 1)

        parsed = parse_response(raw)
        result.update(parsed)
        result["elapsed_sec"] = elapsed
        print(f"  [{index}/{total}] {account_id} >> {parsed['verdict']} "
              f"({parsed['confidence_level']}) [{elapsed}s]")

    except requests.exceptions.ConnectionError:
        result["status"] = "ERROR"
        result["error"]  = "Cannot reach Ollama"
        print(f"  [{index}/{total}] {account_id} >> ERROR: Ollama unreachable")

    except Exception as exc:
        result["status"] = "ERROR"
        result["error"]  = str(exc)
        print(f"  [{index}/{total}] {account_id} >> ERROR: {exc}")

    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Batch Customer ID audit via Ollama")
    parser.add_argument("--input",      default=DEFAULT_INPUT,   help="Batch JSON input file")
    parser.add_argument("--model",      default=DEFAULT_MODEL,   help="Ollama model")
    parser.add_argument("--workers",    type=int, default=DEFAULT_WORKERS, help="Concurrent workers")
    parser.add_argument("--output-dir", default=".",             help="Directory for output files")
    args = parser.parse_args()

    # -- Load input --
    if not os.path.exists(args.input):
        sys.exit(f"ERROR: Input file not found: {args.input}")

    with open(args.input) as f:
        accounts = json.load(f)

    if not isinstance(accounts, list):
        sys.exit("ERROR: Input JSON must be a list of account objects")

    total = len(accounts)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(args.output_dir, exist_ok=True)
    out_csv  = os.path.join(args.output_dir, f"audit_results_{timestamp}.csv")
    out_json = os.path.join(args.output_dir, f"audit_results_{timestamp}.json")

    print(f"\nBatch Entity Resolution Audit")
    print(f"{'='*50}")
    print(f"Input file  : {args.input}")
    print(f"Accounts    : {total}")
    print(f"Model       : {args.model}")
    print(f"Workers     : {args.workers}")
    print(f"Output CSV  : {out_csv}")
    print(f"Output JSON : {out_json}")
    print(f"{'='*50}\n")

    # -- Run concurrently --
    results = []
    t_start = time.time()

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(process_account, entry, args.model, i + 1, total): entry
            for i, entry in enumerate(accounts)
        }
        for future in as_completed(futures):
            results.append(future.result())

    # Sort results by account_id for deterministic output
    results.sort(key=lambda r: r.get("account_id", ""))

    elapsed_total = round(time.time() - t_start, 1)

    # -- Write JSON (full detail) --
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)

    # -- Write CSV (summary, no raw_response column) --
    csv_fields = [
        "account_id", "record_count", "status", "error",
        "old_customer_id", "new_customer_id",
        "trigger_record", "triggering_change", "clustering_outcome",
        "confidence_level", "confidence_reason",
        "verdict", "verdict_reason",
        "elapsed_sec",
    ]
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)

    # -- Print summary --
    ok      = [r for r in results if r["status"] == "OK"]
    errors  = [r for r in results if r["status"] == "ERROR"]
    verdicts = {}
    for r in ok:
        v = r.get("verdict", "UNKNOWN")
        verdicts[v] = verdicts.get(v, 0) + 1

    print(f"\n{'='*50}")
    print(f"BATCH COMPLETE  ({elapsed_total}s total)")
    print(f"{'='*50}")
    print(f"  Processed : {len(ok)}/{total}")
    print(f"  Errors    : {len(errors)}")
    print(f"  Verdicts  :")
    for v, count in sorted(verdicts.items()):
        print(f"    {v:<15} {count}")
    print(f"\n  CSV  >> {out_csv}")
    print(f"  JSON >> {out_json}\n")


if __name__ == "__main__":
    main()
