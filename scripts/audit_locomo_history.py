"""Audit the historical (pre-benchmark-subsetting) LoCoMo conversations.

The public benchmark file ``data/raw/locomo10.json`` is a subset of a larger
initial LoCoMo release.  The authors' repository still links the original
archive (35 conversation files, raw dialogue only, no QA).  This script decides
whether the conversations that are NOT in the benchmark are usable as unlabeled
self-play worlds, using only raw-dialogue evidence:

* structure: contiguous sessions, dia_id integrity, speakers, empties;
* chronology: parseable, monotonic session dates and gap distribution;
* continuity: named entities that persist across sessions;
* repetition/templating: duplicate turn openings, distinct n-grams;
* contamination: exact-turn overlap with the benchmark conversations;
* draft-vs-release drift: how the archive copy of each BENCHMARK conversation
  differs from its released version (a direct measure of how much annotator
  cleanup the unreleased conversations did not receive).

It deliberately reports the same statistics for the 10 benchmark conversations
so quality is judged relatively, never against an invented threshold.

Usage:
    python scripts/audit_locomo_history.py --archive /tmp/locomo-initial-50.zip \
        --benchmark data/raw/locomo10.json --output outputs/data_audits/locomo_history_audit.json
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import zipfile
from collections import Counter
from datetime import datetime
from pathlib import Path

DATE_RE = re.compile(r"(\d{1,2}):(\d{2})\s*(am|pm) on (\d{1,2}) (\w+),? (\d{4})", re.I)
SESSION_RE = re.compile(r"session_(\d+)$")
STOP_CAPS = {
    "I", "The", "It", "That", "This", "Thanks", "Thank", "Yeah", "Yes", "No", "Wow", "Oh",
    "Hey", "Hi", "Hello", "Sure", "Great", "Good", "Sounds", "What", "How", "Have", "Do",
    "Did", "That's", "It's", "I'm", "I've", "I'd", "I'll", "You", "We", "My", "Your", "So",
    "But", "And", "Well", "Definitely", "Absolutely", "Congrats", "Congratulations", "Awesome",
    "Amazing", "Cool", "Nice", "Sorry", "Glad", "Can", "Let", "Just", "Thank", "Looks", "Take",
    "Any", "Was", "Is", "Are", "Wow!", "Haha", "Maybe", "Right", "Still", "Really", "Ah",
    "Oh!", "Hope", "Love", "Enjoy", "Also", "Anyway", "Anything", "Everything", "Which",
    "When", "Where", "Why", "Who", "If", "As", "At", "In", "On", "For", "With", "Of", "To",
}


def load_archive(path: str) -> dict[str, dict]:
    out = {}
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            m = re.fullmatch(r"locomo/(\d+)\.json", name)
            if m:
                out[m.group(1)] = json.loads(z.read(name))
    return out


def load_benchmark(path: str) -> dict[str, dict]:
    return {
        s["sample_id"].removeprefix("conv-"): s["conversation"]
        for s in json.loads(Path(path).read_text(encoding="utf-8"))
    }


def sessions_of(conv: dict) -> list[tuple[int, str | None, list[dict]]]:
    rows = []
    for key, value in conv.items():
        m = SESSION_RE.fullmatch(key)
        if m and isinstance(value, list):
            rows.append((int(m.group(1)), conv.get(f"{key}_date_time"), value))
    return sorted(rows, key=lambda row: row[0])


def parse_date(text: str | None) -> datetime | None:
    m = DATE_RE.search(text or "")
    if not m:
        return None
    hour, minute, ampm, day, month, year = m.groups()
    try:
        return datetime.strptime(
            f"{hour}:{minute} {ampm.upper()} {day} {month} {year}", "%I:%M %p %d %B %Y"
        )
    except ValueError:
        return None


def norm(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", text.lower()).split())


def audit_conversation(conv: dict) -> dict:
    sess = sessions_of(conv)
    numbers = [n for n, _d, _t in sess]
    speakers = {conv.get("speaker_a"), conv.get("speaker_b")}
    turns = [t for _n, _d, ts in sess for t in ts]
    issues = Counter()
    if numbers != list(range(1, len(numbers) + 1)):
        issues["noncontiguous_sessions"] += 1
    orphan = sum(
        1 for k in conv
        if k.endswith("_date_time") and k.removesuffix("_date_time") not in conv
    )
    same_speaker_runs = 0
    words = []
    for n, _date, ts in sess:
        if not ts:
            issues["empty_session"] += 1
        for i, t in enumerate(ts, 1):
            if t.get("dia_id") != f"D{n}:{i}":
                issues["bad_dia_id"] += 1
            if t.get("speaker") not in speakers:
                issues["unknown_speaker"] += 1
            text = (t.get("text") or "").strip()
            if not text:
                issues["empty_text"] += 1
            words.append(len(text.split()))
            if i > 1 and ts[i - 2].get("speaker") == t.get("speaker"):
                same_speaker_runs += 1
    dates = [parse_date(d) for _n, d, _t in sess]
    parsed = [d for d in dates if d is not None]
    if len(parsed) != len(dates):
        issues["unparseable_date"] += len(dates) - len(parsed)
    nonmono = sum(1 for a, b in zip(parsed, parsed[1:]) if b <= a)
    gaps = [(b - a).total_seconds() / 86400 for a, b in zip(parsed, parsed[1:]) if b > a]

    # Named-entity continuity across sessions (proper-noun-like tokens, minus
    # the two speaker names and common sentence-initial words).
    names = {str(s).split()[0] for s in speakers if s}
    per_session: list[set[str]] = []
    for _n, _d, ts in sess:
        found = set()
        for t in ts:
            for m in re.finditer(r"(?<![.!?]\s)(?<!^)\b([A-Z][a-z]{2,})\b", t.get("text") or ""):
                tok = m.group(1)
                if tok not in STOP_CAPS and tok not in names:
                    found.add(tok)
        per_session.append(found)
    seen = Counter(tok for s in per_session for tok in s)
    entities = len(seen)
    carried = sum(1 for c in seen.values() if c >= 2)
    consecutive = [
        len(a & b) / max(1, len(a | b)) for a, b in zip(per_session, per_session[1:])
    ]

    # Repetition/templating.
    normed = [norm(t.get("text") or "") for t in turns]
    openings = Counter(" ".join(x.split()[:5]) for x in normed if len(x.split()) >= 5)
    dup_open = sum(c - 1 for c in openings.values() if c > 1)
    tri = [tuple(x.split()[i:i + 3]) for x in normed for i in range(max(0, len(x.split()) - 2))]
    distinct3 = len(set(tri)) / max(1, len(tri))
    firsts = Counter(norm(ts[0].get("text") or "")[:20] for _n, _d, ts in sess if ts)
    return {
        "sessions": len(sess),
        "turns": len(turns),
        "images": sum(1 for t in turns if t.get("img_url") or t.get("blip_caption")),
        "orphan_date_keys": orphan,
        "issues": dict(issues),
        "same_speaker_consecutive_frac": same_speaker_runs / max(1, len(turns)),
        "words_per_turn_mean": statistics.fmean(words) if words else 0.0,
        "nonmonotonic_dates": nonmono,
        "gap_days_median": statistics.median(gaps) if gaps else None,
        "gap_days_max": max(gaps) if gaps else None,
        "span_days": (parsed[-1] - parsed[0]).days if len(parsed) > 1 else 0,
        "entities": entities,
        "entity_carryover_frac": carried / max(1, entities),
        "consecutive_session_entity_jaccard": (
            statistics.fmean(consecutive) if consecutive else 0.0
        ),
        "duplicate_turn_opening_frac": dup_open / max(1, len(turns)),
        "distinct_trigram_ratio": distinct3,
        "repeated_session_openers": sum(c - 1 for c in firsts.values() if c > 1),
    }


def draft_vs_release(archive_conv: dict, released_conv: dict) -> dict:
    a = {t["dia_id"]: t for _n, _d, ts in sessions_of(archive_conv) for t in ts}
    r = {t["dia_id"]: t for _n, _d, ts in sessions_of(released_conv) for t in ts}
    same = sum(1 for k in a.keys() & r.keys() if norm(a[k]["text"]) == norm(r[k]["text"]))
    return {
        "archive_turns": len(a),
        "released_turns": len(r),
        "identical_text": same,
        "edited_text": len(a.keys() & r.keys()) - same,
        "only_in_archive": len(a.keys() - r.keys()),
        "only_in_release": len(r.keys() - a.keys()),
    }


def aggregate(rows: list[dict]) -> dict:
    def mean(key):
        vals = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
        return round(statistics.fmean(vals), 4) if vals else None
    return {
        "conversations": len(rows),
        "sessions": sum(r["sessions"] for r in rows),
        "turns": sum(r["turns"] for r in rows),
        "structural_issue_total": sum(sum(r["issues"].values()) for r in rows),
        "nonmonotonic_dates_total": sum(r["nonmonotonic_dates"] for r in rows),
        **{k: mean(k) for k in (
            "sessions", "words_per_turn_mean", "gap_days_median", "span_days",
            "entity_carryover_frac", "consecutive_session_entity_jaccard",
            "duplicate_turn_opening_frac", "distinct_trigram_ratio",
            "same_speaker_consecutive_frac", "repeated_session_openers",
        )},
    }


def contamination(hist: dict[str, dict], bench: dict[str, dict], min_words: int = 8) -> dict:
    bench_turns = {
        norm(t["text"]) for conv in bench.values()
        for _n, _d, ts in sessions_of(conv) for t in ts
        if len(t["text"].split()) >= min_words
    }
    per_conv = {}
    for cid, conv in hist.items():
        hits = sum(
            1 for _n, _d, ts in sessions_of(conv) for t in ts
            if len(t["text"].split()) >= min_words and norm(t["text"]) in bench_turns
        )
        per_conv[cid] = hits
    return {"min_words": min_words, "conversations_with_hits": {k: v for k, v in per_conv.items() if v}}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", required=True)
    parser.add_argument("--benchmark", default="data/raw/locomo10.json")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    archive = load_archive(args.archive)
    bench = load_benchmark(args.benchmark)
    hist_ids = sorted(set(archive) - set(bench), key=int)
    bench_ids = sorted(set(bench) & set(archive), key=int)
    assert len(bench_ids) == len(bench), "benchmark conversation missing from archive"

    hist = {cid: audit_conversation(archive[cid]) for cid in hist_ids}
    released = {cid: audit_conversation(bench[cid]) for cid in bench_ids}
    drift = {cid: draft_vs_release(archive[cid], bench[cid]) for cid in bench_ids}
    report = {
        "archive": args.archive,
        "historical_ids": hist_ids,
        "benchmark_ids": bench_ids,
        "historical_aggregate": aggregate(list(hist.values())),
        "benchmark_released_aggregate": aggregate(list(released.values())),
        "historical_per_conversation": hist,
        "benchmark_per_conversation": released,
        "benchmark_archive_vs_release": drift,
        "contamination_vs_benchmark": contamination(
            {cid: archive[cid] for cid in hist_ids}, bench
        ),
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({
        "historical": report["historical_aggregate"],
        "benchmark_released": report["benchmark_released_aggregate"],
        "contamination": report["contamination_vs_benchmark"],
    }, indent=2))
    tot = Counter()
    for row in drift.values():
        tot.update({k: v for k, v in row.items()})
    print("archive-vs-release (benchmark convs):", dict(tot))


if __name__ == "__main__":
    main()
