"""
Entity Resolution Auditor
Analyzes account history to assess whether a Customer ID change was justified.
Usage:
  python analyze_customer_id.py                        # uses DemogHist.json
  python analyze_customer_id.py --history my_file.json
  python analyze_customer_id.py --model qwen3:8b
"""

import argparse
import json
import sys
import requests

OLLAMA_URL = "http://localhost:11434/api/generate"
DEFAULT_MODEL = "qwen3:8b"
DEFAULT_HISTORY = "DemogHist.json"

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


def load_history(path: str) -> list:
    with open(path, "r") as f:
        data = json.load(f)
    # Accept either a bare list or {"history": [...]}
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and "history" in data:
        return data["history"]
    # Single record wrapped in object — treat as single-item list
    return [data]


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
        "options": {
            "temperature": 0.1,   # low temp for deterministic structured output
            "top_p": 0.9,
            "num_predict": 1024,
        },
    }

    try:
        resp = requests.post(OLLAMA_URL, json=payload, timeout=120)
        resp.raise_for_status()
    except requests.exceptions.ConnectionError:
        sys.exit("ERROR: Cannot reach Ollama at http://localhost:11434 — is it running?")
    except requests.exceptions.HTTPError as e:
        sys.exit(f"ERROR: Ollama returned {e.response.status_code}: {e.response.text}")

    return resp.json().get("response", "").strip()


def main():
    parser = argparse.ArgumentParser(description="Audit Customer ID changes in account history")
    parser.add_argument("--history", default=DEFAULT_HISTORY, help="Path to history JSON file")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Ollama model to use")
    args = parser.parse_args()

    print(f"Loading history from : {args.history}")
    print(f"Using model          : {args.model}")
    print(f"Sending to Ollama    : {OLLAMA_URL}\n")

    history = load_history(args.history)
    print(f"Records loaded       : {len(history)}\n")
    print("=" * 60)
    print("Analyzing ... (this may take 10-30 seconds)")
    print("=" * 60 + "\n")

    result = call_ollama(history, args.model)
    print(result)


if __name__ == "__main__":
    main()
