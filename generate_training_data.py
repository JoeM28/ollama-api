"""
Training Data Generator for Customer ID Audit Fine-tuning
Generates synthetic labeled account histories covering all verdict scenarios.

Usage:
  python generate_training_data.py                     # generates training_data.jsonl
  python generate_training_data.py --count 300 --output my_data.jsonl
"""

import argparse
import json
import random
import uuid
from datetime import datetime, timedelta

random.seed(42)

# ---------------------------------------------------------------------------
# Name pools
# ---------------------------------------------------------------------------
FIRST_NAMES = ["James", "Sarah", "Michael", "Linda", "David", "Maria",
               "Robert", "Jennifer", "William", "Patricia", "John", "Barbara",
               "Carlos", "Aisha", "Wei", "Priya", "Omar", "Elena"]

LAST_NAMES  = ["Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia",
               "Miller", "Davis", "Martinez", "Wilson", "Anderson", "Taylor",
               "Thomas", "Hernandez", "Moore", "Martin", "Jackson", "Lee",
               "Patel", "Kim", "Chen", "Nguyen", "Rivera", "Robinson"]

STREETS     = ["142 Maple Ave", "88 Birchwood Lane", "500 Harbor Blvd",
               "33 Sunset Blvd", "220 Oak Street", "9301 Westlake Dr",
               "4400 Pine Road", "7 Elm Court", "801 River Walk",
               "1250 Congress Ave", "66 Mission Street", "300 Main St"]

CITIES_STATES = [("Austin", "TX", "78701"), ("Denver", "CO", "80203"),
                 ("Seattle", "WA", "98101"), ("Phoenix", "AZ", "85001"),
                 ("Chicago", "IL", "60601"), ("Miami", "FL", "33101"),
                 ("Boston", "MA", "02101"), ("Portland", "OR", "97201"),
                 ("Nashville", "TN", "37201"), ("Atlanta", "GA", "30301")]

EMAIL_DOMAINS = ["gmail.com", "yahoo.com", "outlook.com", "mail.com",
                 "work.com", "corp.net", "personal.io"]

STATUS_CODES = ["ACTIVE", "ACTIVE", "ACTIVE", "SUSPENDED", "UNDER_REVIEW"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def random_account_id():
    return f"ACC-{random.randint(10000, 99999)}"

def random_customer_id():
    return f"CUST-{random.randint(100000, 999999)}"

def random_national_id():
    return f"XXX-XX-{random.randint(1000, 9999)}"

def random_dob():
    start = datetime(1955, 1, 1)
    end   = datetime(2000, 12, 31)
    return (start + timedelta(days=random.randint(0, (end - start).days))).strftime("%Y-%m-%d")

def random_phone():
    return f"{random.randint(200,999)}-{random.randint(200,999)}-{random.randint(1000,9999)}"

def random_email(first, last):
    domain = random.choice(EMAIL_DOMAINS)
    style  = random.choice([
        f"{first.lower()}.{last.lower()}@{domain}",
        f"{first[0].lower()}.{last.lower()}@{domain}",
        f"{last.lower()}{random.randint(10,99)}@{domain}",
    ])
    return style

def random_address():
    city, state, zip_ = random.choice(CITIES_STATES)
    return {"street": random.choice(STREETS), "city": city, "state": state, "zip": zip_}

def random_timestamp(base: datetime, delta_hours: int = 0):
    t = base + timedelta(hours=delta_hours, minutes=random.randint(0, 59))
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")

def make_demographics(first, last, address, email, phone, nid, dob):
    return {"firstName": first, "lastName": last, "address": address,
            "email": email, "phone": phone, "nationalId": nid, "dateOfBirth": dob}

def record(record_id, event_type, account_id, status, demo, cust_id, changed_fields,
           clustering_triggered, clustering_outcome, prev_cust_id, triggering_record_id, ts):
    return {
        "recordId": record_id,
        "timestamp": ts,
        "eventType": event_type,
        "account": {"accountId": account_id, "statusCode": status},
        "demographics": demo,
        "customerId": cust_id,
        "changeDetail": {
            "changedFields": changed_fields,
            "clusteringTriggered": clustering_triggered,
            "clusteringOutcome": clustering_outcome,
            "previousCustomerId": prev_cust_id,
            "triggeringRecordId": triggering_record_id,
        }
    }


# ---------------------------------------------------------------------------
# Scenario builders
# Each returns (history_list, verdict, confidence, triggering_change_desc)
# ---------------------------------------------------------------------------

def scenario_lastname_change():
    """ACCURATE / HIGH — lastName changed"""
    acct      = random_account_id()
    cid_old   = random_customer_id()
    cid_new   = random_customer_id()
    first     = random.choice(FIRST_NAMES)
    last_old  = random.choice(LAST_NAMES)
    last_new  = random.choice([l for l in LAST_NAMES if l != last_old])
    addr      = random_address()
    email     = random_email(first, last_old)
    phone     = random_phone()
    nid       = random_national_id()
    dob       = random_dob()
    status    = random.choice(STATUS_CODES)
    base      = datetime(2023, random.randint(1,12), random.randint(1,28))

    demo_orig = make_demographics(first, last_old, addr, email, phone, nid, dob)
    demo_new  = make_demographics(first, last_new, addr, email, phone, nid, dob)

    h = [
        record("history-2", "ACCOUNT_CREATED", acct, status, demo_orig, cid_old,
               [], False, None, None, None, random_timestamp(base)),
        record("history-1", "DEMOGRAPHIC_UPDATE", acct, status, demo_new, cid_old,
               ["lastName"], True, "PENDING", None, None, random_timestamp(base, 48)),
        record("current", "CUSTOMER_ID_REASSIGNMENT", acct, status, demo_new, cid_new,
               ["customerId"], False, "REASSIGNED", cid_old, "history-1", random_timestamp(base, 49)),
    ]
    return h, "ACCURATE", "HIGH", f"lastName changed from {last_old} to {last_new}"


def scenario_nationalid_change():
    """ACCURATE / HIGH — nationalId changed"""
    acct      = random_account_id()
    cid_old   = random_customer_id()
    cid_new   = random_customer_id()
    first     = random.choice(FIRST_NAMES)
    last      = random.choice(LAST_NAMES)
    addr      = random_address()
    email     = random_email(first, last)
    phone     = random_phone()
    nid_old   = random_national_id()
    nid_new   = random_national_id()
    dob       = random_dob()
    status    = random.choice(STATUS_CODES)
    base      = datetime(2023, random.randint(1,12), random.randint(1,28))

    demo_orig = make_demographics(first, last, addr, email, phone, nid_old, dob)
    demo_new  = make_demographics(first, last, addr, email, phone, nid_new, dob)

    h = [
        record("history-3", "ACCOUNT_CREATED", acct, status, demo_orig, cid_old,
               [], False, None, None, None, random_timestamp(base)),
        record("history-2", "DEMOGRAPHIC_UPDATE", acct, status, demo_new, cid_old,
               ["nationalId"], True, "PENDING", None, None, random_timestamp(base, 30)),
        record("history-1", "CUSTOMER_ID_REASSIGNMENT", acct, status, demo_new, cid_new,
               ["customerId"], False, "REASSIGNED", cid_old, "history-2", random_timestamp(base, 31)),
        record("current", "DEMOGRAPHIC_UPDATE", acct, status,
               make_demographics(first, last, random_address(), email, phone, nid_new, dob),
               cid_new, ["address"], True, "NO_CHANGE", None, None, random_timestamp(base, 200)),
    ]
    return h, "ACCURATE", "HIGH", f"nationalId changed from {nid_old} to {nid_new}"


def scenario_dob_change():
    """ACCURATE / HIGH — dateOfBirth changed"""
    acct      = random_account_id()
    cid_old   = random_customer_id()
    cid_new   = random_customer_id()
    first     = random.choice(FIRST_NAMES)
    last      = random.choice(LAST_NAMES)
    addr      = random_address()
    email     = random_email(first, last)
    phone     = random_phone()
    nid       = random_national_id()
    dob_old   = random_dob()
    dob_new   = random_dob()
    status    = random.choice(STATUS_CODES)
    base      = datetime(2023, random.randint(1,12), random.randint(1,28))

    demo_orig = make_demographics(first, last, addr, email, phone, nid, dob_old)
    demo_new  = make_demographics(first, last, addr, email, phone, nid, dob_new)

    h = [
        record("history-2", "ACCOUNT_CREATED", acct, status, demo_orig, cid_old,
               [], False, None, None, None, random_timestamp(base)),
        record("history-1", "DEMOGRAPHIC_UPDATE", acct, status, demo_new, cid_old,
               ["dateOfBirth"], True, "PENDING", None, None, random_timestamp(base, 60)),
        record("current", "CUSTOMER_ID_REASSIGNMENT", acct, status, demo_new, cid_new,
               ["customerId"], False, "REASSIGNED", cid_old, "history-1", random_timestamp(base, 61)),
    ]
    return h, "ACCURATE", "HIGH", f"dateOfBirth changed from {dob_old} to {dob_new}"


def scenario_email_only_change():
    """INACCURATE / LOW — only email changed"""
    acct      = random_account_id()
    cid_old   = random_customer_id()
    cid_new   = random_customer_id()
    first     = random.choice(FIRST_NAMES)
    last      = random.choice(LAST_NAMES)
    addr      = random_address()
    email_old = random_email(first, last)
    email_new = random_email(first, last)
    phone     = random_phone()
    nid       = random_national_id()
    dob       = random_dob()
    status    = random.choice(STATUS_CODES)
    base      = datetime(2023, random.randint(1,12), random.randint(1,28))

    demo_orig = make_demographics(first, last, addr, email_old, phone, nid, dob)
    demo_new  = make_demographics(first, last, addr, email_new, phone, nid, dob)

    h = [
        record("history-2", "ACCOUNT_CREATED", acct, status, demo_orig, cid_old,
               [], False, None, None, None, random_timestamp(base)),
        record("history-1", "DEMOGRAPHIC_UPDATE", acct, status, demo_new, cid_old,
               ["email"], True, "PENDING", None, None, random_timestamp(base, 20)),
        record("current", "CUSTOMER_ID_REASSIGNMENT", acct, status, demo_new, cid_new,
               ["customerId"], False, "REASSIGNED", cid_old, "history-1", random_timestamp(base, 21)),
    ]
    return h, "INACCURATE", "LOW", f"email changed from {email_old} to {email_new}"


def scenario_phone_only_change():
    """INACCURATE / LOW — only phone changed"""
    acct      = random_account_id()
    cid_old   = random_customer_id()
    cid_new   = random_customer_id()
    first     = random.choice(FIRST_NAMES)
    last      = random.choice(LAST_NAMES)
    addr      = random_address()
    email     = random_email(first, last)
    phone_old = random_phone()
    phone_new = random_phone()
    nid       = random_national_id()
    dob       = random_dob()
    status    = random.choice(STATUS_CODES)
    base      = datetime(2023, random.randint(1,12), random.randint(1,28))

    demo_orig = make_demographics(first, last, addr, email, phone_old, nid, dob)
    demo_new  = make_demographics(first, last, addr, email, phone_new, nid, dob)

    h = [
        record("history-2", "ACCOUNT_CREATED", acct, status, demo_orig, cid_old,
               [], False, None, None, None, random_timestamp(base)),
        record("history-1", "DEMOGRAPHIC_UPDATE", acct, status, demo_new, cid_old,
               ["phone"], True, "PENDING", None, None, random_timestamp(base, 15)),
        record("current", "CUSTOMER_ID_REASSIGNMENT", acct, status, demo_new, cid_new,
               ["customerId"], False, "REASSIGNED", cid_old, "history-1", random_timestamp(base, 16)),
    ]
    return h, "INACCURATE", "LOW", f"phone changed from {phone_old} to {phone_new}"


def scenario_address_only_change():
    """INACCURATE / LOW — only address changed"""
    acct      = random_account_id()
    cid_old   = random_customer_id()
    cid_new   = random_customer_id()
    first     = random.choice(FIRST_NAMES)
    last      = random.choice(LAST_NAMES)
    addr_old  = random_address()
    addr_new  = random_address()
    email     = random_email(first, last)
    phone     = random_phone()
    nid       = random_national_id()
    dob       = random_dob()
    status    = random.choice(STATUS_CODES)
    base      = datetime(2023, random.randint(1,12), random.randint(1,28))

    demo_orig = make_demographics(first, last, addr_old, email, phone, nid, dob)
    demo_new  = make_demographics(first, last, addr_new, email, phone, nid, dob)

    h = [
        record("history-3", "ACCOUNT_CREATED", acct, status, demo_orig, cid_old,
               [], False, None, None, None, random_timestamp(base)),
        record("history-2", "DEMOGRAPHIC_UPDATE", acct, status, demo_new, cid_old,
               ["address"], True, "PENDING", None, None, random_timestamp(base, 100)),
        record("history-1", "CUSTOMER_ID_REASSIGNMENT", acct, status, demo_new, cid_new,
               ["customerId"], False, "REASSIGNED", cid_old, "history-2", random_timestamp(base, 101)),
        record("current", "DEMOGRAPHIC_UPDATE", acct, status, demo_new, cid_new,
               ["phone"], True, "NO_CHANGE", None, None, random_timestamp(base, 200)),
    ]
    return h, "INACCURATE", "LOW", f"address changed from {addr_old['street']} to {addr_new['street']}"


def scenario_firstname_change():
    """NEEDS_REVIEW / MEDIUM — only firstName changed (ambiguous)"""
    acct       = random_account_id()
    cid_old    = random_customer_id()
    cid_new    = random_customer_id()
    first_old  = random.choice(FIRST_NAMES)
    first_new  = random.choice([f for f in FIRST_NAMES if f != first_old])
    last       = random.choice(LAST_NAMES)
    addr       = random_address()
    email      = random_email(first_old, last)
    phone      = random_phone()
    nid        = random_national_id()
    dob        = random_dob()
    status     = random.choice(STATUS_CODES)
    base       = datetime(2023, random.randint(1,12), random.randint(1,28))

    demo_orig = make_demographics(first_old, last, addr, email, phone, nid, dob)
    demo_new  = make_demographics(first_new, last, addr, email, phone, nid, dob)

    h = [
        record("history-2", "ACCOUNT_CREATED", acct, status, demo_orig, cid_old,
               [], False, None, None, None, random_timestamp(base)),
        record("history-1", "DEMOGRAPHIC_UPDATE", acct, status, demo_new, cid_old,
               ["firstName"], True, "PENDING", None, None, random_timestamp(base, 40)),
        record("current", "CUSTOMER_ID_REASSIGNMENT", acct, status, demo_new, cid_new,
               ["customerId"], False, "REASSIGNED", cid_old, "history-1", random_timestamp(base, 41)),
    ]
    return h, "NEEDS_REVIEW", "MEDIUM", f"firstName changed from {first_old} to {first_new}"


def scenario_lastname_and_address():
    """ACCURATE / HIGH — lastName + address changed together (high-identity field present)"""
    acct      = random_account_id()
    cid_old   = random_customer_id()
    cid_new   = random_customer_id()
    first     = random.choice(FIRST_NAMES)
    last_old  = random.choice(LAST_NAMES)
    last_new  = random.choice([l for l in LAST_NAMES if l != last_old])
    addr_old  = random_address()
    addr_new  = random_address()
    email     = random_email(first, last_old)
    phone     = random_phone()
    nid       = random_national_id()
    dob       = random_dob()
    status    = random.choice(STATUS_CODES)
    base      = datetime(2023, random.randint(1,12), random.randint(1,28))

    demo_orig = make_demographics(first, last_old, addr_old, email, phone, nid, dob)
    demo_new  = make_demographics(first, last_new, addr_new, email, phone, nid, dob)

    h = [
        record("history-2", "ACCOUNT_CREATED", acct, status, demo_orig, cid_old,
               [], False, None, None, None, random_timestamp(base)),
        record("history-1", "DEMOGRAPHIC_UPDATE", acct, status, demo_new, cid_old,
               ["lastName", "address"], True, "PENDING", None, None, random_timestamp(base, 72)),
        record("current", "CUSTOMER_ID_REASSIGNMENT", acct, status, demo_new, cid_new,
               ["customerId"], False, "REASSIGNED", cid_old, "history-1", random_timestamp(base, 73)),
    ]
    return h, "ACCURATE", "HIGH", f"lastName changed from {last_old} to {last_new} along with address"


def scenario_email_and_phone():
    """INACCURATE / LOW — email + phone changed (both low-identity)"""
    acct      = random_account_id()
    cid_old   = random_customer_id()
    cid_new   = random_customer_id()
    first     = random.choice(FIRST_NAMES)
    last      = random.choice(LAST_NAMES)
    addr      = random_address()
    email_old = random_email(first, last)
    email_new = random_email(first, last)
    phone_old = random_phone()
    phone_new = random_phone()
    nid       = random_national_id()
    dob       = random_dob()
    status    = random.choice(STATUS_CODES)
    base      = datetime(2023, random.randint(1,12), random.randint(1,28))

    demo_orig = make_demographics(first, last, addr, email_old, phone_old, nid, dob)
    demo_new  = make_demographics(first, last, addr, email_new, phone_new, nid, dob)

    h = [
        record("history-2", "ACCOUNT_CREATED", acct, status, demo_orig, cid_old,
               [], False, None, None, None, random_timestamp(base)),
        record("history-1", "DEMOGRAPHIC_UPDATE", acct, status, demo_new, cid_old,
               ["email", "phone"], True, "PENDING", None, None, random_timestamp(base, 10)),
        record("current", "CUSTOMER_ID_REASSIGNMENT", acct, status, demo_new, cid_new,
               ["customerId"], False, "REASSIGNED", cid_old, "history-1", random_timestamp(base, 11)),
    ]
    return h, "INACCURATE", "LOW", f"email and phone changed, no high-identity field affected"


def scenario_long_history_accurate():
    """ACCURATE / HIGH — longer history, lastName change buried in middle"""
    acct      = random_account_id()
    cid_old   = random_customer_id()
    cid_new   = random_customer_id()
    first     = random.choice(FIRST_NAMES)
    last_old  = random.choice(LAST_NAMES)
    last_new  = random.choice([l for l in LAST_NAMES if l != last_old])
    addr      = random_address()
    email_1   = random_email(first, last_old)
    email_2   = random_email(first, last_new)
    phone     = random_phone()
    nid       = random_national_id()
    dob       = random_dob()
    status    = random.choice(STATUS_CODES)
    base      = datetime(2022, random.randint(1,6), random.randint(1,28))

    demo_v1 = make_demographics(first, last_old, addr, email_1, phone, nid, dob)
    demo_v2 = make_demographics(first, last_new, addr, email_1, phone, nid, dob)
    demo_v3 = make_demographics(first, last_new, addr, email_2, phone, nid, dob)
    addr2   = random_address()
    demo_v4 = make_demographics(first, last_new, addr2, email_2, phone, nid, dob)

    h = [
        record("history-4", "ACCOUNT_CREATED", acct, status, demo_v1, cid_old,
               [], False, None, None, None, random_timestamp(base)),
        record("history-3", "DEMOGRAPHIC_UPDATE", acct, status, demo_v2, cid_old,
               ["lastName"], True, "PENDING", None, None, random_timestamp(base, 200)),
        record("history-2", "CUSTOMER_ID_REASSIGNMENT", acct, status, demo_v2, cid_new,
               ["customerId"], False, "REASSIGNED", cid_old, "history-3", random_timestamp(base, 201)),
        record("history-1", "DEMOGRAPHIC_UPDATE", acct, status, demo_v3, cid_new,
               ["email"], True, "NO_CHANGE", None, None, random_timestamp(base, 500)),
        record("current", "DEMOGRAPHIC_UPDATE", acct, status, demo_v4, cid_new,
               ["address"], True, "NO_CHANGE", None, None, random_timestamp(base, 800)),
    ]
    return h, "ACCURATE", "HIGH", f"lastName changed from {last_old} to {last_new}"


# ---------------------------------------------------------------------------
# Scenario registry with relative weights (how often each appears in training)
# ---------------------------------------------------------------------------
SCENARIOS = [
    (scenario_lastname_change,       18),
    (scenario_nationalid_change,     13),
    (scenario_dob_change,            13),
    (scenario_email_only_change,     13),
    (scenario_phone_only_change,      9),
    (scenario_address_only_change,    9),
    (scenario_firstname_change,      12),   # bumped — drives NEEDS_REVIEW
    (scenario_lastname_and_address,   8),
    (scenario_email_and_phone,        7),
    (scenario_long_history_accurate,  6),
]

POPULATION  = [fn for fn, w in SCENARIOS for _ in range(w)]


# ---------------------------------------------------------------------------
# Prompt builder — mirrors the system prompt in analyze_customer_id.py
# ---------------------------------------------------------------------------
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


def build_expected_output(history: list, verdict: str, confidence: str, trigger_desc: str) -> str:
    """Build a deterministic expected output for the training example."""

    # Find the reassignment record
    reassignment = next((r for r in history if r["eventType"] == "CUSTOMER_ID_REASSIGNMENT"), None)
    trigger_rec  = next((r for r in history if r["recordId"] == (reassignment or {}).get("changeDetail", {}).get("triggeringRecordId")), None)

    account_id   = history[0]["account"]["accountId"]
    old_cid      = (reassignment or {}).get("changeDetail", {}).get("previousCustomerId", "N/A")
    new_cid      = (reassignment or {}).get("customerId", "N/A")
    trig_rec_id  = (reassignment or {}).get("changeDetail", {}).get("triggeringRecordId", "N/A")
    clustering   = (reassignment or {}).get("changeDetail", {}).get("clusteringOutcome", "N/A")

    # Reason and observations vary by verdict
    if verdict == "ACCURATE":
        reason = (
            f"A demographic change was recorded at {trig_rec_id}, triggering the clustering engine. "
            f"The changed field ({trigger_desc.split(' changed')[0]}) is a high-identity signal, "
            f"indicating the account may belong to a different person. "
            f"The clustering engine evaluated the change and reassigned the Customer ID accordingly."
        )
        confidence_reason = (
            f"The triggering field is a strong identity signal with a clear REASSIGNED outcome "
            f"and a valid triggeringRecordId linking the demographic change to the reassignment."
        )
        verdict_reason = (
            f"The Customer ID change is justified because a high-identity field changed, "
            f"providing strong evidence that the account identity shifted."
        )
        observations = (
            f"All subsequent clustering evaluations after the reassignment returned NO_CHANGE, "
            f"consistent with low-identity field updates. No anomalies detected in the history chain."
        )
    elif verdict == "INACCURATE":
        reason = (
            f"A demographic update at {trig_rec_id} triggered clustering, but the changed field "
            f"({trigger_desc.split(' changed')[0]}) is a low-identity signal that does not indicate "
            f"a different person. No high-identity fields (lastName, nationalId, dateOfBirth) changed. "
            f"The Customer ID reassignment therefore lacks demographic justification."
        )
        confidence_reason = (
            f"The triggering field is a weak identity signal, and no corroborating high-identity "
            f"field changes are present in the history to support a reassignment."
        )
        verdict_reason = (
            f"The Customer ID change is not justified because only a low-identity field changed, "
            f"which is insufficient grounds for treating this as a different customer."
        )
        observations = (
            f"The core identity fields (lastName, nationalId, dateOfBirth) remain unchanged throughout "
            f"the history. This reassignment may warrant manual review or a clustering rule correction."
        )
    else:  # NEEDS_REVIEW
        reason = (
            f"A demographic change at {trig_rec_id} triggered clustering and led to a Customer ID "
            f"reassignment. The changed field carries moderate identity weight — it is neither a "
            f"clearly high-identity signal (like nationalId) nor a clearly low-identity one. "
            f"Additional context or manual review is needed to confirm the decision."
        )
        confidence_reason = (
            f"The triggering field has ambiguous identity strength; the evidence neither clearly "
            f"supports nor refutes the reassignment."
        )
        verdict_reason = (
            f"The change cannot be definitively classified without additional context. "
            f"A manual review is recommended to determine whether the demographic change represents "
            f"a true identity shift."
        )
        observations = (
            f"Flag for manual review. Consider whether the field change is consistent with a known "
            f"life event (e.g. legal name change) or an error requiring correction."
        )

    return f"""CUSTOMER ID CHANGE ANALYSIS
============================
Account ID         : {account_id}
Old Customer ID    : {old_cid}
New Customer ID    : {new_cid}

TRIGGER RECORD     : {trig_rec_id}
Triggering Change  : {trigger_desc}
Clustering Outcome : PENDING -> {clustering}

REASON FOR CHANGE  :
{reason}

CONFIDENCE LEVEL   : {confidence}
CONFIDENCE REASON  : {confidence_reason}

VERDICT            : {verdict}
VERDICT REASON     : {verdict_reason}

ADDITIONAL OBSERVATIONS:
{observations}"""


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count",  type=int, default=200, help="Number of training examples")
    parser.add_argument("--output", default="training_data.jsonl", help="Output JSONL file")
    args = parser.parse_args()

    examples = []
    verdict_counts = {}

    for i in range(args.count):
        scenario_fn = random.choice(POPULATION)
        history, verdict, confidence, trigger_desc = scenario_fn()

        user_message   = "Here is the account history JSON to analyze:\n\n" + json.dumps(history, indent=2)
        expected_output = build_expected_output(history, verdict, confidence, trigger_desc)

        example = {
            "messages": [
                {"role": "system",    "content": SYSTEM_PROMPT},
                {"role": "user",      "content": user_message},
                {"role": "assistant", "content": expected_output},
            ]
        }
        examples.append(example)
        verdict_counts[verdict] = verdict_counts.get(verdict, 0) + 1

    with open(args.output, "w") as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")

    print(f"Generated {args.count} training examples -> {args.output}")
    print("Verdict distribution:")
    for v, c in sorted(verdict_counts.items()):
        print(f"  {v:<15} {c:>4}  ({100*c//args.count}%)")


if __name__ == "__main__":
    main()
