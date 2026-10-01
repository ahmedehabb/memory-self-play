"""Why do temporal questions fail? Mechanism census over a judged writer_search validation.

For every temporal question: find bank entries (current or history version) citing a gold
evidence span, and check whether the version that carries the evidence shows the evidence
session's date as [recorded], whether its fact uses relative time wording, and whether the
writer supplied an explicit event_time.

Usage: python scripts/temporal_mechanisms.py PIPE.judged.jsonl PIPE_memory.json [--dump N]
"""
from __future__ import annotations

import ast
import collections
import json
import re
import sys
from pathlib import Path

REL = re.compile(
    r"\b(yesterday|today|tonight|tomorrow|last (?:week|weekend|month|year|night|monday|tuesday|wednesday|"
    r"thursday|friday|saturday|sunday)|next (?:week|weekend|month|year|monday|tuesday|wednesday|thursday|"
    r"friday|saturday|sunday)|this (?:week|weekend|month|year|past)|(?:a|one|two|three|four|five|few|couple of|"
    r"\d+) (?:days?|weeks?|months?|years?) ago|recently|the other day|earlier this)\b", re.I)


def as_list(v):
    if isinstance(v, list):
        return v
    try:
        return ast.literal_eval(v) if v else []
    except (ValueError, SyntaxError):
        return []


def main():
    pipe_path, mem_path = sys.argv[1:3]
    dump = int(sys.argv[sys.argv.index("--dump") + 1]) if "--dump" in sys.argv else 0
    raw = json.load(open(Path(__file__).resolve().parents[1] / "data/raw/locomo10.json"))
    session_date = {}
    for conv in raw:
        cid = "locomo_" + conv["sample_id"]
        for k, v in conv["conversation"].items():
            m = re.fullmatch(r"session_(\d+)_date_time", k)
            if m:
                session_date[(cid, f"s{m.group(1)}")] = v
    memory = json.load(open(mem_path))
    versions = collections.defaultdict(list)  # (conv, span) -> [(fact, recorded_dates, event_time, is_current)]
    for conv, bank in memory.items():
        for e in bank["entries"]:
            vs = [(e, True)] + [(h, False) for h in as_list(e.get("history")) if isinstance(h, dict)]
            for v, cur in vs:
                recs = [s.get("timestamp") if isinstance(s, dict) else None for s in as_list(v.get("source_sessions"))]
                for s in as_list(v.get("source_span_ids")):
                    versions[(conv, str(s))].append((str(v.get("fact", "")), recs, v.get("event_time"), cur))
    rows = [json.loads(l) for l in open(pipe_path)]
    census = collections.Counter()
    by_ok = collections.defaultdict(collections.Counter)
    ex = collections.defaultdict(list)
    for r in rows:
        if r.get("qtype") != "temporal":
            continue
        ok = float(r.get("judge_J") or 0) >= 1
        ev = [str(x) for x in as_list(r.get("evidence_ids"))]
        conv = r["conversation"]
        cands = [(s, v) for s in ev for v in versions.get((conv, s), [])]
        if not cands:
            mech = "no_citing_entry"
        else:
            anchored = [v for s, v in cands if session_date.get((conv, s.split(":")[0])) in (v[1] or [])]
            rel = [v for s, v in cands if REL.search(v[0])]
            evt = [v for s, v in cands if v[2]]
            if evt:
                mech = "has_event_time"
            elif not anchored:
                mech = "anchor_lost(recorded!=evidence session)"
            elif any(REL.search(v[0]) for v in anchored):
                mech = "anchored+relative_wording(solver must compute)"
            else:
                mech = "anchored+no_relative_wording"
        census[mech] += 1
        by_ok[mech]["correct" if ok else "wrong"] += 1
        if not ok:
            ex[mech].append((r["question"], r["gold"], r["prediction"], [(v[0][:120], v[1], v[2], "CUR" if v[3] else "HIST") for s, v in cands][:2],
                             [session_date.get((conv, s.split(":")[0])) for s in ev]))
    n = sum(census.values())
    print(f"temporal questions: {n}")
    for mech, c in census.most_common():
        k = by_ok[mech]
        print(f"  {mech:52s} {c:3d} ({c / n:5.1%})  correct {k['correct']:3d}  wrong {k['wrong']:3d}  acc {k['correct'] / max(1, c):.2f}")
    for mech, items in ex.items():
        for q, g, p, cands, dates in items[:dump]:
            print(f"\n[{mech}] Q: {q}\n  gold: {g} | pred: {p}\n  evidence session dates: {dates}\n  citing versions: {cands}")


if __name__ == "__main__":
    main()
