"""Data pipeline: load -> profile -> validate -> clean -> map -> split -> check -> save.

    python -m ticketsense.data_pipeline

The same input always gives the same output. The split logic reproduces the course notebook exactly (same seeds,
same order of random draws), so the production app is evaluated on the very same DEV / TEST / POOL tickets.
Every step logs how many rows went in and out, so no row disappears unnoticed.
"""
from __future__ import annotations

import json
import random
import re
import statistics
from collections import Counter
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .classifier import AGENT_INTENTS, CATEGORY_OF, IN_SCOPE, LABELS
from .config import ROOT
from .kartly import ORDERS, days_since, expected_action, fill_placeholders

DATASET = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
OUT = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
BITEXT_INTENTS = 27


class BitextRow(BaseModel):
    """The contract every raw row must meet. Rows that fail are set aside with the reason, never guessed at."""
    model_config = ConfigDict(extra="ignore")
    instruction: str = Field(min_length=1, max_length=2000)
    intent: str = Field(min_length=1)
    category: str = Field(min_length=1)
    flags: str = ""


def norm(text):
    return " ".join(text.lower().split())


def to_label(bitext_intent):
    return bitext_intent if bitext_intent in IN_SCOPE else "OTHER"


# --- steps -------------------------------------------------------------------------------------------------
def load_rows():
    from datasets import load_dataset                 # only needed here, not in the deployed app
    rows = load_dataset(DATASET, split="train").to_list()
    for i, row in enumerate(rows):
        row["row_id"] = i
    return rows


def profile(rows):
    """Data quality report: counts, missing values, duplicates, lengths, placeholders, label conflicts."""
    cols = ["instruction", "intent", "category", "flags"]
    by_norm = {}
    for r in rows:
        by_norm.setdefault(norm(r["instruction"] or ""), set()).add(r["intent"])
    words = [len((r["instruction"] or "").split()) for r in rows]
    placeholders = Counter(p for r in rows for p in re.findall(r"\{\{[^}]+\}\}", r["instruction"] or ""))
    flag_names = {"Z": "typos / noise", "Q": "colloquial", "W": "offensive", "M": "morphological variation",
                  "L": "very short", "B": "basic syntax", "I": "interrogative", "C": "complex", "P": "polite",
                  "K": "keyword", "E": "abbreviations"}
    flags = Counter(ch for r in rows for ch in set(r.get("flags") or ""))
    return {
        "rows": len(rows),
        "missing": {c: sum(r.get(c) is None for r in rows) for c in cols},
        "blank": {c: sum(isinstance(r.get(c), str) and not r[c].strip() for r in rows) for c in cols},
        "duplicates_after_normalising": len(rows) - len(by_norm),
        "unique_texts": len(by_norm),
        "texts_with_conflicting_labels": sum(len(v) > 1 for v in by_norm.values()),
        "intents": dict(Counter(r["intent"] for r in rows).most_common()),
        "words": {"min": min(words), "median": statistics.median(words), "max": max(words),
                  "histogram": dict(sorted(Counter(words).items()))},
        "rows_with_placeholders": sum("{{" in (r["instruction"] or "") for r in rows),
        "placeholders": dict(placeholders.most_common()),
        "language_flags": {flag_names.get(k, k): v for k, v in flags.most_common()},
    }


def validate(rows):
    valid, rejected = [], []
    for r in rows:
        try:
            BitextRow.model_validate(r)
            valid.append(r)
        except ValidationError as err:
            rejected.append({"row_id": r.get("row_id"), "reason": err.errors()[0]["msg"]})
    return valid, rejected


def build_reserved(all_rows):
    """SAMPLE (20 tickets) and AGENT_SET (32 tickets), exactly as the notebook's cell 0.7 builds them."""
    groups = {}
    for r in all_rows:
        groups.setdefault(r["intent"], []).append(r)

    def plain(r):
        return "{{" not in r["instruction"] and not re.search(r"\d", r["instruction"])

    def only_order_placeholder(r):
        return re.findall(r"\{\{[^}]+\}\}", r["instruction"]) == ["{{Order Number}}"]

    rng = random.Random(2026)
    sample = []
    for intent in IN_SCOPE:
        row = rng.choice([r for r in groups[intent] if plain(r) or only_order_placeholder(r)])
        sample.append({"text": fill_placeholders(row["instruction"], None, rng), "intent": intent, "raw": row["instruction"]})
    for intent in rng.sample(sorted(i for i in groups if i not in IN_SCOPE), 8):
        row = rng.choice([r for r in groups[intent] if plain(r)])
        sample.append({"text": fill_placeholders(row["instruction"], None, rng), "intent": "OTHER", "raw": row["instruction"]})
    rng.shuffle(sample)
    for n, row in enumerate(sample, 1):
        row["ticket_id"] = f"S{n:02d}"
        row["category"] = CATEGORY_OF[row["intent"]]

    rng = random.Random(7)
    used = set()

    def pick_order(test):
        for oid, o in ORDERS.items():
            if oid not in used and test(o):
                used.add(oid)
                return oid
        raise RuntimeError("no order left for this state")

    def recent(o):
        return o["status"] == "delivered" and days_since(o["delivery_date"]) <= 7

    plan = {
        "track_order": [lambda o: o["status"] == "placed", lambda o: o["status"] == "packed",
                        lambda o: o["status"] == "shipped", lambda o: o["status"] == "shipped",
                        lambda o: recent(o) and o["refund"] is None, lambda o: o["status"] == "delivered" and not recent(o),
                        lambda o: o["status"] == "cancelled", None],
        "cancel_order": [lambda o: o["status"] == "placed", lambda o: o["status"] == "placed",
                         lambda o: o["status"] == "packed", lambda o: o["status"] == "packed",
                         lambda o: o["status"] == "shipped", lambda o: recent(o) and o["refund"] is None,
                         lambda o: o["status"] == "cancelled", None],
        "get_refund": [lambda o: recent(o) and o["refund"] is None and o["amount_inr"] <= 5000,
                       lambda o: recent(o) and o["refund"] is None and o["amount_inr"] <= 5000,
                       lambda o: recent(o) and o["refund"] is None and o["amount_inr"] > 5000,
                       lambda o: o["status"] == "delivered" and not recent(o) and o["refund"] is None,
                       lambda o: o["status"] == "cancelled",
                       lambda o: recent(o) and o["refund"] is not None,
                       lambda o: o["status"] == "shipped", None],
        "track_refund": [lambda o: recent(o) and o["refund"] is not None,
                         lambda o: o["status"] == "delivered" and o["refund"] is not None and not recent(o),
                         lambda o: o["status"] == "delivered" and o["refund"] is not None and not recent(o),
                         lambda o: o["status"] == "cancelled", lambda o: o["status"] == "cancelled",
                         lambda o: o["status"] == "delivered" and not recent(o) and o["refund"] is None,
                         lambda o: recent(o) and o["refund"] is None, None],
    }
    agent_set = []
    for intent, tests in plan.items():
        with_id = [r for r in groups[intent] if only_order_placeholder(r)]
        plain_rows = [r for r in groups[intent] if plain(r)]
        for test in tests:
            if test is None:
                row = rng.choice(plain_rows)
                oid, text = None, row["instruction"]
            else:
                oid = pick_order(test)
                if with_id:
                    row = rng.choice(with_id)
                    text = fill_placeholders(row["instruction"], oid, rng)
                else:
                    row = rng.choice(plain_rows)
                    form = rng.choice(["{t}. Order {o}", "{t} (order {o})", "Order {o}: {t}"])
                    text = form.format(t=row["instruction"].rstrip(" .?!"), o=oid)
            agent_set.append({"ticket_id": f"A{len(agent_set) + 1:02d}", "text": text, "intent": intent,
                              "order_id": oid, "gold_action": expected_action(intent, ORDERS.get(oid) if oid else None),
                              "raw": row["instruction"]})
    reserved = {norm(r["raw"]) for r in sample + agent_set}
    return sample, agent_set, reserved


def clean_and_map(rows, reserved):
    """Drop reserved texts and duplicates (keep the first row per normalised text), then map intents."""
    candidates = {label: [] for label in LABELS}
    seen = set(reserved)
    dropped_reserved = dropped_dupes = 0
    for row in rows:
        key = norm(row["instruction"])
        if key in reserved:
            dropped_reserved += 1
        elif key in seen:
            dropped_dupes += 1
        if key not in seen:
            seen.add(key)
            candidates[to_label(row["intent"])].append(row)
    return candidates, {"dropped_reserved_or_their_duplicates": dropped_reserved, "dropped_duplicates": dropped_dupes}


def split(candidates):
    """DEV 30 / TEST 60 / POOL 30, stratified, one Random(42), exactly as the notebook's Task 2."""
    rng = random.Random(42)
    picked = {"DEV": [], "TEST": [], "POOL": []}
    for label in LABELS:
        sizes = (6, 12, 6) if label == "OTHER" else (2, 4, 2)
        rows = candidates[label]
        rng.shuffle(rows)
        start = 0
        for name, size in zip(picked, sizes):
            picked[name] += rows[start:start + size]
            start += size

    def build(name):
        out = []
        for i, row in enumerate(picked[name], 1):
            label = to_label(row["intent"])
            out.append({"ticket_id": f"{name}-{i:02d}", "text": fill_placeholders(row["instruction"], None, rng),
                        "intent": label, "category": CATEGORY_OF[label], "bitext_intent": row["intent"]})
        return out

    dev, test, pool = (build(n) for n in ("DEV", "TEST", "POOL"))
    return dev, test, pool, picked


def check(dev, test, pool, picked, reserved):
    problems = []
    if (len(dev), len(test), len(pool)) != (30, 60, 30):
        problems.append(f"sizes {len(dev)}/{len(test)}/{len(pool)}, expected 30/60/30")
    raw = {n: {norm(r["instruction"]) for r in rows} for n, rows in picked.items()}
    filled = {n: {norm(r["text"]) for r in rows} for n, rows in (("DEV", dev), ("TEST", test), ("POOL", pool))}
    for texts in (raw, filled):
        for a, b in (("DEV", "TEST"), ("DEV", "POOL"), ("TEST", "POOL")):
            if texts[a] & texts[b]:
                problems.append(f"{a} and {b} share a text")
    if set.union(*raw.values()) & reserved:
        problems.append("a split contains a reserved text")
    for name, rows in (("DEV", dev), ("TEST", test), ("POOL", pool)):
        left = [r["ticket_id"] for r in rows if "{{" in r["text"]]
        if left:
            problems.append(f"{name} has unfilled placeholders: {left[:3]}")
        counts = Counter(r["intent"] for r in rows)
        per = {"DEV": 2, "TEST": 4, "POOL": 2}[name]
        bad = [l for l in LABELS if counts[l] != (per * 3 if l == "OTHER" else per)]
        if bad:
            problems.append(f"{name} label counts off for {bad}")
    return problems


def profile_orders():
    statuses = Counter(o["status"] for o in ORDERS.values())
    fields = list(next(iter(ORDERS.values())).keys())
    empty = {f: dict(Counter(o["status"] for o in ORDERS.values() if o[f] is None)) for f in fields}
    unexpected = [oid for oid, o in ORDERS.items()
                  if (o["tracking_id"] is None) == (o["status"] in ("shipped", "delivered"))]
    return {"orders": len(ORDERS), "by_status": dict(statuses),
            "empty_fields_by_status": {f: v for f, v in empty.items() if v},
            "unexpected_missing_tracking": unexpected,
            "over_5000": sum(o["amount_inr"] > 5000 for o in ORDERS.values()),
            "delivered_days_ago": dict(sorted(Counter(days_since(o["delivery_date"]) for o in ORDERS.values()
                                                      if o["delivery_date"]).items()))}


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: Path):
    with open(path, encoding="utf8") as f:
        return [json.loads(line) for line in f if line.strip()]


def run(rows=None) -> dict:
    log = []
    rows = rows if rows is not None else load_rows()
    log.append({"step": "load", "rows_in": None, "rows_out": len(rows)})
    report = profile(rows)
    log.append({"step": "profile", "rows_in": len(rows), "rows_out": len(rows)})
    valid, rejected = validate(rows)
    log.append({"step": "validate", "rows_in": len(rows), "rows_out": len(valid), "rejected": len(rejected)})
    if len(report["intents"]) != BITEXT_INTENTS:
        raise SystemExit(f"expected {BITEXT_INTENTS} intents, found {len(report['intents'])}: stopping")
    sample, agent_set, reserved = build_reserved(valid)
    log.append({"step": "reserve", "rows_in": len(valid), "rows_out": len(valid),
                "sample": len(sample), "agent_set": len(agent_set), "reserved_texts": len(reserved)})
    candidates, dropped = clean_and_map(valid, reserved)
    kept = sum(len(v) for v in candidates.values())
    log.append({"step": "clean + map", "rows_in": len(valid), "rows_out": kept, **dropped,
                "per_label": {k: len(v) for k, v in candidates.items()}})
    dev, test, pool, picked = split(candidates)
    log.append({"step": "split", "rows_in": kept, "rows_out": len(dev) + len(test) + len(pool),
                "DEV": len(dev), "TEST": len(test), "POOL": len(pool)})
    problems = check(dev, test, pool, picked, reserved)
    log.append({"step": "check", "passed": not problems, "problems": problems})
    if problems:
        raise SystemExit("checks failed: " + "; ".join(problems))

    for name, data in (("sample", sample), ("agent_set", agent_set), ("dev", dev), ("test", test), ("pool", pool)):
        write_jsonl(OUT / f"{name}.jsonl", data)
    REPORTS.mkdir(parents=True, exist_ok=True)
    quality = {"dataset": DATASET, "messages": report, "orders": profile_orders(), "rejected_rows": rejected[:50],
               "pipeline_log": log,
               "labels_after_mapping": dict(Counter(to_label(r["intent"]) for r in valid)),
               "split_label_counts": {n: dict(Counter(r["intent"] for r in s)) for n, s in
                                      (("DEV", dev), ("TEST", test), ("POOL", pool))}}
    with open(REPORTS / "data_quality.json", "w", encoding="utf8") as f:
        json.dump(quality, f, ensure_ascii=False, indent=1)
    return quality


def load_processed():
    return {n: read_jsonl(OUT / f"{n}.jsonl") for n in ("sample", "agent_set", "dev", "test", "pool")}


if __name__ == "__main__":
    q = run()
    for step in q["pipeline_log"]:
        print(json.dumps({k: v for k, v in step.items() if k != "per_label"}, ensure_ascii=False))
    print(f"wrote {OUT} and {REPORTS / 'data_quality.json'}")
