#!/usr/bin/env python3
"""Open memory datasets -> MemSP training streams, with deterministic train/test splits.

2026-11-02 (user-approved mixture). Five open corpora are converted into the
stream format of ``preprocess_dialogs.load_locomo``::

    {"stream_id", "sessions": [{"session_id": "s<k>", "timestamp", "turns": [{"speaker", "text"}]}], "source"}

Rules (user):
* chat TEXT ONLY enters training rows; every dataset question/answer/summary/
  persona/event annotation stays out of the training files. The QA of the test
  streams is written to separate evaluation files only.
* nothing is invented: a session keeps the source's own date (re-formatted into
  LoCoMo's "1:56 pm on 8 May, 2023" form so the trainer's date parser reads it)
  or the source's relative gap; a session with neither gets an EMPTY timestamp.
  Photo captions appear only where the dataset ships the caption text.
* ``session_id`` is always ``s1..sN`` in timeline order, so span ids ``s<k>:<turn>``
  and the trainer's ``evidence_session_number`` index the timeline directly.

Sources (stream id prefixes; ``*_train-`` / ``*_test-`` carry the split):
  realtalk_chat-<n>          REALTALK (Apache-2.0), 10 real 21-day chats
  msc_train-<id> / msc_test-<id>              Multi-Session Chat (>= 3 sessions)
  cchron_train-<id> / cchron_test-<id>        Conversation Chronicles (5 sessions)
  lme_train-<qid> / lme_test-<qid>            LongMemEval-S (cleaned) haystacks
  memops_train-<file> / memops_test-<file>    MemOps (MIT) long injected histories

Usage (builds every artifact; see ``main`` for the paths):
  PYTHONPATH=. python examples/memsp/open_memory_datasets.py --build-all
"""

from __future__ import annotations

import argparse
import datetime as _dt
import glob
import hashlib
import itertools
import json
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

sys.path.insert(0, str(Path(__file__).resolve().parent))  # the eval env ships a site-packages "examples"
from preprocess_dialogs import load_longmemeval, n_tokens  # noqa: E402

RAW = REPO / "data/raw"
TAG = "20261102"
SPLIT_SEED = f"open_mix_{TAG}"

REALTALK_DIR = RAW / "realtalk/repo/data"
MSC_DIR = RAW / "msc"
CCHRON_DIR = RAW / "conversation_chronicles"
LME_PATH = RAW / "longmemeval_cleaned/longmemeval_s_cleaned.json"
MEMOPS_DIR = RAW / "memops/repo/generated_result/4-inject_evidence_with_distractors"

# Question category -> the trainer's qtype names (single_hop/multi_hop/temporal/open_domain).
# The original category is always kept next to it in the question's "category" field.
REALTALK_QTYPES = {1: "multi_hop", 2: "temporal", 3: "open_domain"}  # LoCoMo numbering (evaluate_memory.py)
LME_QTYPES = {
    "single-session-user": "single_hop",
    "single-session-assistant": "single_hop",
    "knowledge-update": "single_hop",
    "single-session-preference": "open_domain",
    "multi-session": "multi_hop",
    "temporal-reasoning": "temporal",
}
MEMOPS_QTYPES = {
    "TargetBinding": "single_hop",
    "CandidateDisambiguation": "single_hop",
    "OperationTrace": "multi_hop",
    "StateTransition": "temporal",
    "StateTrajectory": "temporal",
    "OperationApplication": "open_domain",
}

# Conversation Chronicles' five gap labels (paper: hours/days/weeks/months/years after
# the previous session). "A couple of years" is a truncated spelling of the last label
# in ~15% of rows; it is completed to the same label, nothing else is changed.
CCHRON_GAPS = {
    "A few hours after", "A few days after", "A few weeks after",
    "A few months after", "A couple of years after",
}
_ORDINALS = ("first", "second", "third", "fourth", "fifth")


def stable_key(source: str, item: str) -> str:
    """Deterministic, seed-tagged ordering key (no RNG state, no Python hash salt)."""
    return hashlib.sha256(f"{SPLIT_SEED}:{source}:{item}".encode()).hexdigest()


def locomo_timestamp(moment: _dt.datetime) -> str:
    """LoCoMo's session date form ("1:56 pm on 8 May, 2023"); seconds are dropped."""
    hour = moment.hour % 12 or 12
    return f"{hour}:{moment.minute:02d} {'am' if moment.hour < 12 else 'pm'} on {moment.day} {moment.strftime('%B')}, {moment.year}"


def realtalk_datetime(value: str) -> Optional[_dt.datetime]:
    """REALTALK '29.12.2023, 22:42:04' (day.month.year) -> datetime, None if unparsable."""
    try:
        return _dt.datetime.strptime(str(value).strip(), "%d.%m.%Y, %H:%M:%S")
    except ValueError:
        return None


def lme_datetime(value: str) -> Optional[_dt.datetime]:
    """LongMemEval '2023/05/20 (Sat) 02:21' -> datetime, None if unparsable."""
    match = re.fullmatch(r"\s*(\d{4}/\d{2}/\d{2}) \(\w+\) (\d{2}:\d{2})\s*", str(value))
    if not match:
        return None
    return _dt.datetime.strptime(" ".join(match.groups()), "%Y/%m/%d %H:%M")


# ---------------------------------------------------------------------------
# REALTALK
# ---------------------------------------------------------------------------

def _realtalk_stream_id(path: Path) -> str:
    number = int(re.match(r"Chat_(\d+)_", path.name).group(1))
    return f"realtalk_chat-{number}"


def _realtalk_session_keys(chat: dict) -> List[int]:
    return sorted(int(k.split("_")[1]) for k in chat if re.fullmatch(r"session_\d+", k))


def load_realtalk(data_dir: Path = REALTALK_DIR) -> List[dict]:
    """REALTALK chats -> streams. QA, events and image file names are not read.

    Turn text is ``clean_text``; a turn whose source carries a ``blip_caption`` gets
    the LoCoMo ``[shared photo: <caption>]`` suffix (313 turns; no caption is ever
    generated). Session dates are the source's ``session_<k>_date_time``.
    """
    streams = []
    for path in sorted(data_dir.glob("Chat_*.json"), key=lambda p: int(p.name.split("_")[1])):
        chat = json.load(open(path))
        sessions = []
        for number in _realtalk_session_keys(chat):
            turns = []
            for turn in chat[f"session_{number}"] or []:
                text = str(turn.get("clean_text") or "").strip()
                if turn.get("blip_caption"):
                    text = f"{text} [shared photo: {turn['blip_caption']}]".strip()
                if text:
                    turns.append({"speaker": str(turn["speaker"]), "text": text})
            if not turns:
                continue
            raw_date = chat.get(f"session_{number}_date_time", "")
            moment = realtalk_datetime(raw_date)
            sessions.append({
                "session_id": f"s{len(sessions) + 1}",
                "timestamp": locomo_timestamp(moment) if moment else str(raw_date or ""),
                "turns": turns,
            })
        streams.append({"stream_id": _realtalk_stream_id(path), "sessions": sessions, "source": "realtalk"})
    return streams


def realtalk_participants(data_dir: Path = REALTALK_DIR) -> Dict[str, List[str]]:
    """stream_id -> the two participants (speaker labels, case-folded: 'elise' == 'Elise')."""
    out = {}
    for path in sorted(data_dir.glob("Chat_*.json")):
        chat = json.load(open(path))
        out[_realtalk_stream_id(path)] = sorted({str(v).strip().casefold() for v in chat["name"].values()})
    return out


_DIA_RE = re.compile(r"D?\s*(\d+)\s*:\s*(\d+)(?:\s*-\s*D?\s*(\d+)\s*:\s*(\d+))?", re.I)


def _parse_realtalk_evidence(values: Sequence[str]) -> List[Tuple[int, int]]:
    """Official dia ids, tolerant of the source's ranges/separators ('D12:3-D12:5; D13:1')."""
    out = []
    for value in values:
        for match in _DIA_RE.finditer(str(value)):
            s1, t1 = int(match.group(1)), int(match.group(2))
            if match.group(3) and int(match.group(3)) == s1 and int(match.group(4)) >= t1:
                out.extend((s1, t) for t in range(t1, int(match.group(4)) + 1))
            else:
                out.append((s1, t1))
                if match.group(3):
                    out.append((int(match.group(3)), int(match.group(4))))
    return out


def realtalk_questions(stream_ids: Iterable[str], data_dir: Path = REALTALK_DIR) -> Dict[str, List[dict]]:
    """Evaluation QA of the given REALTALK streams in the trainer's question schema.

    ``evidence_ids`` are span ids of the converted stream (``s<k>:<turn>``), resolved
    through each turn's official ``dia_id`` (the source's dia ids have gaps, so the
    position is looked up, never assumed). Evidence the source cites but that names no
    existing turn is kept verbatim in ``source_evidence`` only.
    """
    wanted = set(stream_ids)
    out = {}
    for path in sorted(data_dir.glob("Chat_*.json")):
        sid = _realtalk_stream_id(path)
        if sid not in wanted:
            continue
        chat = json.load(open(path))
        lookup = {}
        position = 0
        for number in _realtalk_session_keys(chat):
            kept = 0
            rows = []
            for turn in chat[f"session_{number}"] or []:
                text = str(turn.get("clean_text") or "").strip() or turn.get("blip_caption")
                if not text:
                    continue
                kept += 1
                rows.append((turn.get("dia_id"), kept))
            if not kept:
                continue
            position += 1
            for dia_id, turn_pos in rows:
                match = re.fullmatch(r"D(\d+):(\d+)", str(dia_id or ""))
                if match:
                    lookup.setdefault((int(match.group(1)), int(match.group(2))), f"s{position}:{turn_pos}")
        n_sessions = position
        questions = []
        for qa in chat.get("qa", []):
            category = qa.get("category")
            if category not in REALTALK_QTYPES or qa.get("answer") is None:
                continue
            evidence_ids = []
            for key in _parse_realtalk_evidence(qa.get("evidence", [])):
                span = lookup.get(key)
                if span and span not in evidence_ids:
                    evidence_ids.append(span)
            sessions = [int(e.split(":")[0][1:]) for e in evidence_ids]
            questions.append({
                "q": str(qa["question"]), "a": str(qa["answer"]),
                "qtype": REALTALK_QTYPES[category], "kind": "final",
                "distance": max(0, n_sessions - min(sessions)) if sessions else 0,
                "evidence_ids": evidence_ids,
                "category": int(category),
                "source": "realtalk",
                "source_evidence": [str(e) for e in qa.get("evidence", [])],
            })
        out[sid] = questions
    return out


def choose_realtalk_split(participants: Dict[str, List[str]], n_test: int = 3,
                          data_dir: Path = REALTALK_DIR) -> Tuple[List[str], List[str], dict]:
    """Test chats minimising people shared with train; ties -> most name-grounded test QA.

    Name-grounded = the question names a speaker label's first word exactly (REALTALK
    QA also uses spelling variants such as 'Muhammad'/'Faheem'/'Kate' for labels
    'Muhhamed'/'Fahim Khan'/'Emi'). Remaining ties: lexicographic.
    """
    ids = sorted(participants, key=lambda s: int(s.split("-")[1]))
    grounded = {}
    for path in data_dir.glob("Chat_*.json"):
        chat = json.load(open(path))
        firsts = {str(v).split()[0].casefold() for v in chat["name"].values()}
        grounded[_realtalk_stream_id(path)] = sum(
            1 for qa in chat["qa"] if qa.get("category") in REALTALK_QTYPES
            and firsts & {w.casefold() for w in re.findall(r"[A-Za-z]+", qa["question"])}
        )
    best = None
    for test in itertools.combinations(ids, n_test):
        train = [s for s in ids if s not in test]
        shared = set().union(*(participants[s] for s in test)) & set().union(*(participants[s] for s in train))
        key = (len(shared), -sum(grounded[s] for s in test), test)
        if best is None or key < best[0]:
            best = (key, list(test), train, sorted(shared))
    (n_shared, neg_grounded, _), test, train, shared = best
    info = {
        "rule": "minimise participants shared between train and test chats; ties -> max "
                "test questions naming a speaker label exactly; then lexicographic",
        "shared_participants": shared, "n_shared": n_shared,
        "test_name_grounded_questions": -neg_grounded,
        "participants": {s: participants[s] for s in ids},
    }
    return train, test, info


# ---------------------------------------------------------------------------
# Multi-Session Chat
# ---------------------------------------------------------------------------

def load_msc(split: str, raw_dir: Path = MSC_DIR, min_sessions: int = 3,
             keep_ids: Optional[Iterable[str]] = None) -> List[dict]:
    """MSC dialogues with >= ``min_sessions`` sessions -> streams (``split``: train/test).

    Only ``dialogue`` and ``speaker`` are read; personas are never shown. The source
    labels the two people 'Speaker 1' / 'Speaker 2' consistently across a dialogue's
    sessions and has no dates or gaps, so every timestamp is empty.
    """
    import pandas as pd

    path = glob.glob(str(raw_dir / f"{split}-*.parquet"))
    if len(path) != 1:
        raise FileNotFoundError(f"expected one MSC {split} parquet in {raw_dir}")
    frame = pd.read_parquet(path[0], columns=["dialoug_id", "session_id", "dialogue", "speaker"])
    keep = set(keep_ids) if keep_ids is not None else None
    streams = []
    for dialog_id, group in frame.groupby("dialoug_id", sort=True):
        sid = f"msc_{split}-{dialog_id}"
        if keep is not None and sid not in keep:
            continue
        if group["session_id"].nunique() < min_sessions:
            continue
        sessions = []
        for row in group.sort_values("session_id").itertuples():
            if len(row.dialogue) != len(row.speaker):
                raise ValueError(f"{sid} session {row.session_id}: speaker/utterance length mismatch")
            turns = [{"speaker": str(s), "text": str(t).strip()} for s, t in zip(row.speaker, row.dialogue) if str(t).strip()]
            if turns:
                sessions.append({"session_id": f"s{len(sessions) + 1}", "timestamp": "", "turns": turns})
        if len(sessions) >= min_sessions:
            streams.append({"stream_id": sid, "sessions": sessions, "source": "msc"})
    return streams


# ---------------------------------------------------------------------------
# Conversation Chronicles
# ---------------------------------------------------------------------------

def cchron_gap_timestamp(label: str, position: int) -> str:
    """The session's relative gap as the source states it, anchored to the previous session."""
    label = str(label or "").strip()
    if position == 0 or label == "Start":
        return ""
    if label == "A couple of years":
        label = "A couple of years after"
    if label not in CCHRON_GAPS:
        raise ValueError(f"unknown Conversation Chronicles time_interval {label!r}")
    return f"{label} the previous session"


def _cchron_stream(record: dict, split: str) -> dict:
    sessions = []
    for position, ordinal in enumerate(_ORDINALS):
        dialogue = record[f"{ordinal}_session_dialogue"]
        speakers = record[f"{ordinal}_session_speakers"]
        if len(dialogue) != len(speakers):
            raise ValueError(f"{record['dataID']} {ordinal} session: speaker/utterance length mismatch")
        turns = [{"speaker": str(s), "text": str(t).strip()} for s, t in zip(speakers, dialogue) if str(t).strip()]
        if turns:
            sessions.append({
                "session_id": f"s{len(sessions) + 1}",
                "timestamp": cchron_gap_timestamp(record["time_interval"][position], len(sessions)),
                "turns": turns,
            })
    return {"stream_id": f"cchron_{split}-{record['dataID']}", "sessions": sessions, "source": "conversation_chronicles"}


_CC_ID_RE = re.compile(r'"dataID"\s*:\s*"([^"]+)"')


def cchron_ids(split: str, raw_dir: Path = CCHRON_DIR) -> List[str]:
    """All dataIDs of a split (cheap: regex on each line, no full JSON parse)."""
    return [_CC_ID_RE.search(line).group(1) for line in open(raw_dir / f"{split}.jsonl")]


def load_cchron(split: str, raw_dir: Path = CCHRON_DIR, keep_ids: Optional[Iterable[str]] = None) -> List[dict]:
    """Conversation Chronicles -> streams (``split``: train/test). Summaries are never read.

    Speakers are the source's role labels ('Neighbors A', 'Mentor', ...). Timestamps
    are the source's gap labels relative to the previous session; session 1 is empty.
    """
    keep = set(keep_ids) if keep_ids is not None else None
    streams = []
    for line in open(raw_dir / f"{split}.jsonl"):
        if keep is not None and _CC_ID_RE.search(line).group(1) not in keep:
            continue
        streams.append(_cchron_stream(json.loads(line), split))
    return streams


# ---------------------------------------------------------------------------
# LongMemEval-S (cleaned)
# ---------------------------------------------------------------------------

def _lme_order(dates: Sequence[str]) -> List[int]:
    """Chronological session order (stable). 211 cleaned haystacks list some same-day
    sessions out of time-of-day order; the source dates decide the timeline."""
    parsed = [lme_datetime(d) for d in dates]
    if any(p is None for p in parsed):
        return list(range(len(dates)))
    return sorted(range(len(dates)), key=lambda i: (parsed[i], i))


def load_lme(path: Path = LME_PATH, items: Optional[list] = None) -> Tuple[List[dict], Dict[str, List[str]]]:
    """LongMemEval-S haystacks via ``preprocess_dialogs.load_longmemeval`` (QA never read).

    Returns (streams keyed ``lme_<question_id>``, stream_id -> original session ids in
    the new s1..sN order). Sessions are put in date order, renamed ``s1..sN`` and dated
    in LoCoMo form; speakers stay ``user`` / ``assistant``.
    """
    raw = load_longmemeval(path) if items is None else _load_longmemeval_items(items)
    streams, id_maps = [], {}
    for stream in raw:
        order = _lme_order([s["timestamp"] for s in stream["sessions"]])
        sessions, original = [], []
        for index in order:
            session = stream["sessions"][index]
            moment = lme_datetime(session["timestamp"])
            original.append(session["session_id"])
            sessions.append({
                "session_id": f"s{len(sessions) + 1}",
                "timestamp": locomo_timestamp(moment) if moment else session["timestamp"],
                "turns": session["turns"],
            })
        streams.append({"stream_id": stream["stream_id"], "sessions": sessions, "source": "longmemeval"})
        id_maps[stream["stream_id"]] = original
    return streams, id_maps


def _load_longmemeval_items(items: list) -> List[dict]:
    """``load_longmemeval`` on already-parsed items (the 277 MB file is read once)."""
    import tempfile

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
        json.dump(items, handle)
        tmp = handle.name
    try:
        return load_longmemeval(Path(tmp))
    finally:
        os.unlink(tmp)


def lme_questions(items: list, stream_ids: Dict[str, str], id_maps: Dict[str, List[str]]) -> Dict[str, List[dict]]:
    """Eval QA for test items. ``stream_ids``: question_id -> stream id of its haystack.

    ``evidence_ids``: the source's ``has_answer`` turns inside the answer sessions, as
    span ids of the converted stream (turn positions counted exactly as
    ``load_longmemeval`` keeps turns: non-empty content). ``evidence_sessions`` lists
    every answer session (some have no flagged turn).
    """
    out = {}
    for item in items:
        qid = item["question_id"]
        if qid not in stream_ids:
            continue
        sid = stream_ids[qid]
        new_index = {orig: i + 1 for i, orig in enumerate(id_maps[sid])}
        evidence_ids, evidence_sessions = [], []
        for orig, session in zip(item["haystack_session_ids"], item["haystack_sessions"]):
            if orig not in item["answer_session_ids"] or orig not in new_index:
                continue
            k = new_index[orig]
            evidence_sessions.append(f"s{k}")
            kept = 0
            for message in session:
                if not message.get("content"):
                    continue
                kept += 1
                if message.get("has_answer"):
                    evidence_ids.append(f"s{k}:{kept}")
        numbers = [int(s[1:]) for s in evidence_sessions]
        moment = lme_datetime(item.get("question_date", ""))
        out[sid] = [{
            "q": str(item["question"]), "a": str(item["answer"]),
            "qtype": LME_QTYPES[item["question_type"]], "kind": "final",
            "distance": max(0, len(id_maps[sid]) - min(numbers)) if numbers else 0,
            "evidence_ids": sorted(set(evidence_ids), key=lambda e: tuple(map(int, e[1:].split(":")))),
            "evidence_sessions": sorted(set(evidence_sessions), key=lambda s: int(s[1:])),
            "category": item["question_type"],
            "abstention": qid.endswith("_abs"),
            "source": "longmemeval_s",
            "source_question_id": qid,
            "question_date": locomo_timestamp(moment) if moment else str(item.get("question_date", "")),
        }]
    return out


def choose_lme_test(items: list, n_test: int = 100) -> Tuple[List[str], Dict[str, int]]:
    """``n_test`` question ids stratified by question_type (largest-remainder allocation)."""
    by_type = defaultdict(list)
    for item in items:
        by_type[item["question_type"]].append(item["question_id"])
    from fractions import Fraction

    total = len(items)
    exact = {t: Fraction(n_test * len(v), total) for t, v in by_type.items()}  # exact: ties stay ties
    alloc = {t: int(x) for t, x in exact.items()}
    for t in sorted(exact, key=lambda t: (-(exact[t] - alloc[t]), t))[: n_test - sum(alloc.values())]:
        alloc[t] += 1
    chosen = []
    for t in sorted(by_type):
        chosen += sorted(by_type[t], key=lambda q: stable_key("lme_test", q))[: alloc[t]]
    return chosen, dict(sorted(alloc.items()))


# ---------------------------------------------------------------------------
# MemOps
# ---------------------------------------------------------------------------

def memops_topic(stem: str) -> str:
    return stem.split("_", 1)[0]


def load_memops(raw_dir: Path = MEMOPS_DIR, keep_stems: Optional[Iterable[str]] = None,
                split_of: Optional[Dict[str, str]] = None) -> List[dict]:
    """MemOps longitudinal histories (50 sessions each) -> streams. Only dialogue text is read.

    Each ``conversations[i]`` (UltraChat session with injected evidence/distractor turns)
    is one session; roles become speakers ``user`` / ``assistant``; no dates exist.
    """
    keep = set(keep_stems) if keep_stems is not None else None
    streams = []
    for path in sorted(raw_dir.glob("*.json")):
        stem = path.stem
        if keep is not None and stem not in keep:
            continue
        record = json.load(open(path))
        sessions = []
        for conversation in sorted(record["conversations"], key=lambda c: int(c["segment_index"])):
            turns = [
                {"speaker": "user" if m.get("role") == "user" else "assistant", "text": str(m.get("content") or "").strip()}
                for m in conversation["dialogue"] if str(m.get("content") or "").strip()
            ]
            if turns:
                sessions.append({"session_id": f"s{len(sessions) + 1}", "timestamp": "", "turns": turns})
        split = (split_of or {}).get(memops_topic(stem), "unsplit")
        streams.append({"stream_id": f"memops_{split}-{stem}", "sessions": sessions, "source": "memops"})
    return streams


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", str(text).casefold())).strip()


def memops_questions(stems: Iterable[str], split: str = "test", raw_dir: Path = MEMOPS_DIR) -> Dict[str, List[dict]]:
    """Longitudinal-setting QA (the setting asked over the whole history) for test files.

    ``gold_provenance`` quotes are located in the injected history (the session the
    injection metadata names for that evidence segment, else any session) and become
    span ids; unmatched quotes are kept only in ``source_provenance``. The rubric is
    kept for a rubric judge; answers are often a sentence or a paragraph.
    """
    out = {}
    for stem in stems:
        record = json.load(open(raw_dir / f"{stem}.json"))
        sid = f"memops_{split}-{stem}"
        convs = sorted(record["conversations"], key=lambda c: int(c["segment_index"]))
        spans = []  # (session k, turn pos, normalized text)
        segment_session = {}
        for k, conversation in enumerate(convs, 1):
            if conversation.get("evidence_inserted") and conversation.get("evidence_segment_index") is not None:
                segment_session[int(conversation["evidence_segment_index"])] = k
            pos = 0
            for message in conversation["dialogue"]:
                if str(message.get("content") or "").strip():
                    pos += 1
                    spans.append((k, pos, _norm(message["content"])))
        n_sessions = len(convs)
        questions = []
        for qa in record["answer"]:
            if qa.get("evaluation_setting") != "longitudinal_operation":
                continue
            evidence_ids = []
            for prov in qa.get("gold_provenance") or []:
                quote = _norm(prov.get("quote", ""))
                if not quote:
                    continue
                preferred = segment_session.get(int(prov.get("segment_index") or 0))
                hits = [(k, p) for k, p, text in spans if quote in text]
                if preferred is not None and any(k == preferred for k, _ in hits):
                    hits = [h for h in hits if h[0] == preferred]
                if hits:
                    span = f"s{hits[0][0]}:{hits[0][1]}"
                    if span not in evidence_ids:
                        evidence_ids.append(span)
            numbers = [int(e.split(":")[0][1:]) for e in evidence_ids]
            questions.append({
                "q": str(qa["question"]), "a": str(qa["expected_answer"]),
                "qtype": MEMOPS_QTYPES[qa["evaluation_type"]], "kind": "final",
                "distance": max(0, n_sessions - min(numbers)) if numbers else 0,
                "evidence_ids": evidence_ids,
                "category": qa["evaluation_type"],
                "operation_type": record.get("operation_type", ""),
                "difficulty": qa.get("difficulty", ""),
                "source": "memops",
                "source_question_id": f"{stem}:{qa.get('question_pair_id', '')}",
                "gold_memory_state": str(qa.get("gold_memory_state", "")),
                "judge_rubric": json.dumps(qa.get("judge_rubric") or {}, ensure_ascii=False),
                "candidate_options": json.dumps(qa.get("candidate_options"), ensure_ascii=False) if qa.get("candidate_options") else "",
                "source_provenance": json.dumps(qa.get("gold_provenance") or [], ensure_ascii=False),
            })
        out[sid] = questions
    return out


# ---------------------------------------------------------------------------
# Session rows, endpoint rows, eval rows
# ---------------------------------------------------------------------------

def session_rows(streams: Iterable[dict]) -> List[dict]:
    """One row per session, the schema of locomo_sessions_with_hist25.parquet."""
    rows = []
    for stream in streams:
        for idx, session in enumerate(stream["sessions"]):
            rows.append({
                "stream_id": stream["stream_id"], "session_idx": idx,
                "sessions": json.dumps([session], ensure_ascii=False),
                "n_sessions": 1, "n_turns": len(session["turns"]),
                "n_tokens": n_tokens([session]), "source": stream["source"],
            })
    return rows


def endpoint_ks(n_sessions: int, min_k: int = 7, stride: int = 1) -> List[int]:
    """Training endpoints of one stream.

    * ``n > min_k``: ``k >= min_k`` like scripts/filter_endpoint_rows.py, every
      ``stride``-th (stride > 1 thins the 48-50-session filler-heavy streams);
    * ``n <= min_k`` (MSC 3-4, Conversation Chronicles 5 sessions): the single endpoint
      ``k = n - 1``, i.e. the whole conversation is one episode from an empty memory
      (the k >= 7 filter alone would drop these streams entirely).
    """
    if n_sessions <= 0:
        return []
    if n_sessions <= min_k:
        return [n_sessions - 1]
    return [k for k in range(min_k, n_sessions) if (k - min_k) % stride == 0]


def run_stage2_builder(sessions_parquet: Path, stream_ids: Sequence[str], output: Path) -> None:
    """examples/memsp/build_stage2_dataset.py (the canonical row builder) on ``stream_ids``."""
    subprocess.run(
        [sys.executable, str(REPO / "examples/memsp/build_stage2_dataset.py"),
         "--sessions-parquet", str(sessions_parquet), "--stream-ids", ",".join(stream_ids),
         "--pool", str(output.with_suffix(".no_pool.jsonl")),  # no stored probes, ever
         "--prefix-cache", str(output.with_suffix(".no_prefix_cache")),
         "--output", str(output)],
        check=True, cwd=REPO,
        # single-threaded BLAS/tokenizer per child: parallel children otherwise exhaust
        # the login node's thread limit (OpenBLAS pthread_create failures, 2026-11-02)
        env={**os.environ, "PYTHONPATH": str(REPO), "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
             "MKL_NUM_THREADS": "1", "TOKENIZERS_PARALLELISM": "false", "RAYON_NUM_THREADS": "1"},
    )


def parallel_stage2(sessions_parquet: Path, stream_ids: Sequence[str], output: Path, workers: int = 8):
    """Build rows for many streams in parallel chunks; returns the concatenated frame."""
    import pandas as pd
    from concurrent.futures import ThreadPoolExecutor

    ids = list(stream_ids)
    chunks = [ids[i::workers] for i in range(workers) if ids[i::workers]]
    parts = [output.with_name(f"{output.stem}.part{i}.parquet") for i in range(len(chunks))]
    with ThreadPoolExecutor(len(chunks)) as pool:
        list(pool.map(lambda a: run_stage2_builder(sessions_parquet, a[0], a[1]), zip(chunks, parts)))
    frame = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    for p in parts:
        p.unlink()
    return frame


def sort_rows(frame):
    order = frame["extra_info"].apply(lambda e: (str(e["stream_id"]), int(e["k"])))
    return frame.iloc[sorted(range(len(frame)), key=lambda i: order.iloc[i])].reset_index(drop=True)


def renumber(frame, start: int = 0):
    """extra_info.index = position in the file (+ start); every other field unchanged."""
    infos = []
    for i, info in enumerate(frame["extra_info"]):
        info = dict(info)
        info["index"] = start + i
        infos.append(info)
    frame = frame.copy()
    frame["extra_info"] = infos
    return frame


# ---------------------------------------------------------------------------
# Audit
# ---------------------------------------------------------------------------

def speaker_style(streams: Sequence[dict]) -> str:
    styles = Counter()
    for stream in streams:
        speakers = {t["speaker"] for s in stream["sessions"] for t in s["turns"]}
        if speakers <= {"user", "assistant"}:
            styles["user/assistant"] += 1
        elif len(speakers) == 2:
            styles["two-person"] += 1
        else:
            styles[f"{len(speakers)} speakers"] += 1
    return ", ".join(f"{k} ({v})" for k, v in styles.most_common())


def audit_row(name: str, streams: Sequence[dict], count_tokens) -> dict:
    """Corpus statistics of ``streams`` (words = whitespace tokens, tokens = actor tokenizer
    over the sessions as the writer reads them, ``render_sessions``)."""
    from quarl.memsp.search_proposer import _session_date
    from quarl.memsp.stage2_prompts import render_sessions

    sessions = [s for st in streams for s in st["sessions"]]
    turns = [t for s in sessions for t in s["turns"]]
    words = [len(t["text"].split()) for t in turns]
    stream_tokens = [count_tokens(render_sessions(st["sessions"])) for st in streams]
    dated = sum(1 for s in sessions if _session_date(s.get("timestamp", "")))
    relative = sum(1 for s in sessions if s.get("timestamp") and not _session_date(s["timestamp"]))
    per_stream = [len(st["sessions"]) for st in streams]
    return {
        "set": name, "streams": len(streams),
        "sessions_per_stream": f"{sum(per_stream) / max(1, len(streams)):.1f} ({min(per_stream, default=0)}-{max(per_stream, default=0)})",
        "turns_per_session": f"{len(turns) / max(1, len(sessions)):.1f}",
        "words_per_turn": f"{sum(words) / max(1, len(words)):.1f} (max {max(words, default=0)})",
        "tokens_per_stream": f"{sum(stream_tokens) / max(1, len(streams)):,.0f}",
        "tokens_total": sum(stream_tokens),
        "dated_share": f"{dated / max(1, len(sessions)):.2f}",
        "relative_gap_share": f"{relative / max(1, len(sessions)):.2f}",
        "speakers": speaker_style(streams),
    }


def excerpt(stream: dict, session_index: int, n_turns: int = 4, width: int = 220) -> str:
    session = stream["sessions"][min(session_index, len(stream["sessions"]) - 1)]
    lines = [f"[{stream['stream_id']} / Session {session['session_id']} — {session['timestamp'] or '(no timestamp)'}]"]
    for turn in session["turns"][:n_turns]:
        text = turn["text"].replace("\n", " ")
        lines.append(f"{turn['speaker']}: {text[:width]}{' …' if len(text) > width else ''}")
    return "\n".join(lines)


def markdown_table(rows: Sequence[dict], columns: Sequence[str]) -> str:
    out = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for row in rows:
        out.append("| " + " | ".join(str(row.get(c, "")) for c in columns) + " |")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Build everything
# ---------------------------------------------------------------------------

def main() -> None:
    import pandas as pd

    from quarl.memsp.memory_budget import load_actor_tokenizer, token_counter
    from quarl.memsp.split_contract import OPEN_TEST_STREAMS, OPEN_TRAIN_STREAMS, split_violations, VALIDATION_STREAMS
    from quarl.memsp.stage2_prompts import (
        render_sessions, writer_ops_messages, writer_system_prompt, writer_task_prompt,
    )

    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--build-all", action="store_true", help="required; builds every artifact below")
    p.add_argument("--streams-dir", type=Path, default=REPO / "data/streams")
    p.add_argument("--audit-dir", type=Path, default=REPO / f"outputs/hourly_monitor/open_mix_{TAG}")
    p.add_argument("--scratch", type=Path, required=True, help="intermediate full-k builds")
    p.add_argument("--msc-train-streams", type=int, default=100)
    p.add_argument("--cchron-train-streams", type=int, default=100)
    p.add_argument("--lme-train-streams", type=int, default=10)
    p.add_argument("--memops-train-streams", type=int, default=12)
    p.add_argument("--long-stride", type=int, default=8,
                   help="endpoint stride for the 48-50-session LME/MemOps streams (k = 7, 15, ...)")
    p.add_argument("--lme-test-questions", type=int, default=100)
    p.add_argument("--memops-test-topic-share", type=float, default=0.2)
    p.add_argument("--max-prompt-length", type=int, default=20480, help="recipe MAX_PROMPT_LENGTH")
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    if not args.build_all:
        p.error("pass --build-all")

    out = args.streams_dir
    paths = {
        "splits": out / f"open_mix_splits_{TAG}.json",
        "sessions": out / f"open_mix_sessions_{TAG}.parquet",
        "train_mix": out / f"open_mix_train_{TAG}.parquet",
        "eval_questions": out / f"open_mix_eval_questions_{TAG}.json",
        "audit": args.audit_dir / "README.md",
    }
    for source in ("realtalk", "msc", "cchron", "lme", "memops"):
        paths[f"train_{source}"] = out / f"open_mix_train_{source}_{TAG}.parquet"
    for source in ("realtalk", "lme", "memops"):
        paths[f"eval_{source}"] = out / f"open_mix_eval_{source}_test_{TAG}.parquet"
    existing = [str(v) for v in paths.values() if v.exists()]
    if existing:
        raise SystemExit(f"refusing to overwrite existing files: {existing}")
    args.scratch.mkdir(parents=True, exist_ok=True)
    args.audit_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = load_actor_tokenizer()
    count_tokens = token_counter(tokenizer)
    empty_prompt = writer_ops_messages(
        writer_task_prompt(budget=1000, bank_tokens=0, bank_entries=0, shown_entries=0, memory="(empty)", sessions=""),
        system_prompt=writer_system_prompt(1000),
    )
    overhead = sum(count_tokens(m["content"]) for m in empty_prompt)
    # The trainer's writer prompt limit is max_prompt_length - 256 (+32 template slack);
    # a session larger than this cannot be written even with an empty memory.
    session_limit = args.max_prompt_length - 256 - 32 - overhead

    def fits(stream: dict) -> bool:
        return all(count_tokens(render_sessions([s])) <= session_limit for s in stream["sessions"])

    def pick(candidates: Sequence[dict], source: str, cap: int, check_fit: bool = False) -> List[dict]:
        ordered = sorted(candidates, key=lambda st: stable_key(source, st["stream_id"]))
        chosen, skipped = [], []
        for stream in ordered:
            if len(chosen) >= cap:
                break
            if check_fit and not fits(stream):
                skipped.append(stream["stream_id"])
                continue
            chosen.append(stream)
        pick.skipped[source] = skipped
        return sorted(chosen, key=lambda st: st["stream_id"])
    pick.skipped = {}

    splits: dict = {"created": "2026-11-02", "seed": SPLIT_SEED,
                    "selection": "sha256(seed:source:id) order, first N", "writer_session_token_limit": session_limit}

    # ---- REALTALK ----
    realtalk = load_realtalk()
    rt_train_ids, rt_test_ids, rt_info = choose_realtalk_split(realtalk_participants())
    rt_by_id = {s["stream_id"]: s for s in realtalk}
    rt_train = [rt_by_id[s] for s in rt_train_ids]
    rt_test = [rt_by_id[s] for s in rt_test_ids]
    if set(rt_test_ids) != {s for s in OPEN_TEST_STREAMS if s.startswith("realtalk_")} or \
            set(rt_train_ids) != {s for s in OPEN_TRAIN_STREAMS if s.startswith("realtalk_")}:
        raise RuntimeError("REALTALK split differs from quarl/memsp/split_contract.py; update the contract first")
    splits["realtalk"] = {"train": rt_train_ids, "test": rt_test_ids, **rt_info}

    # ---- MSC ----
    msc_pool = load_msc("train")
    msc_test = load_msc("test")
    msc_train = pick(msc_pool, "msc", args.msc_train_streams)
    splits["msc"] = {
        "train_pool": len(msc_pool), "train": [s["stream_id"] for s in msc_train],
        "test": "every msc_test-* stream (MSC test split, 501 dialogues with 5 sessions); valid split unused",
        "n_test": len(msc_test), "min_sessions": 3,
        "train_sessions_hist": dict(Counter(len(s["sessions"]) for s in msc_train)),
    }

    # ---- Conversation Chronicles ----
    cc_pool_ids = cchron_ids("train")
    cc_ids = sorted(cc_pool_ids, key=lambda i: stable_key("cchron", f"cchron_train-{i}"))[: args.cchron_train_streams]
    cc_train = sorted(load_cchron("train", keep_ids=cc_ids), key=lambda s: s["stream_id"])
    cc_test_ids = cchron_ids("test")
    cc_test_sample = load_cchron("test", keep_ids=sorted(cc_test_ids, key=lambda i: stable_key("cchron_audit", i))[:200])
    splits["cchron"] = {
        "train_pool": len(cc_pool_ids), "train": [s["stream_id"] for s in cc_train],
        "test": "every cchron_test-* stream (CC test split); valid split unused", "n_test": len(cc_test_ids),
        "timestamp_rule": "session 1 empty ('Start'); session k>1: '<source time_interval> the previous session'",
    }

    # ---- LongMemEval-S ----
    items = json.load(open(LME_PATH))
    lme_streams, lme_maps = load_lme(items=items)
    if len(lme_streams) != len(items):
        raise RuntimeError("LongMemEval haystacks were deduplicated; the question -> stream map is ambiguous")
    test_qids, alloc = choose_lme_test(items, args.lme_test_questions)
    test_set = set(test_qids)
    test_evidence = sorted({s for it in items if it["question_id"] in test_set for s in it["answer_session_ids"]})
    evidence_set = set(test_evidence)
    by_qid = {s["stream_id"][len("lme_"):]: s for s in lme_streams}
    eligible, contaminated = [], []
    for it in items:
        qid = it["question_id"]
        if qid in test_set:
            continue
        (contaminated if set(it["haystack_session_ids"]) & evidence_set else eligible).append(qid)
    lme_train_raw = pick([by_qid[q] for q in eligible], "lme", args.lme_train_streams, check_fit=True)
    lme_train, lme_test, lme_ids = [], [], {}
    for stream, prefix in [(s, "lme_train-") for s in lme_train_raw] + [(by_qid[q], "lme_test-") for q in sorted(test_qids)]:
        qid = stream["stream_id"][len("lme_"):]
        renamed = {**stream, "stream_id": prefix + qid}
        lme_ids[renamed["stream_id"]] = lme_maps[stream["stream_id"]]
        (lme_train if prefix == "lme_train-" else lme_test).append(renamed)
    train_sessions = {s for st in lme_train for s in lme_ids[st["stream_id"]]}
    assert not train_sessions & evidence_set, "LME train stream contains a test evidence session"
    test_hay = {s for st in lme_test for s in lme_ids[st["stream_id"]]}
    oversize_test = [st["stream_id"] for st in lme_test if not fits(st)]
    splits["longmemeval_s"] = {
        "test_question_ids": sorted(test_qids), "test_by_type": alloc,
        "test_evidence_session_ids": test_evidence,
        "eligible_train_haystacks": len(eligible), "haystacks_excluded_for_test_evidence": contaminated,
        "train": [s["stream_id"] for s in lme_train],
        "train_skipped_session_over_token_limit": pick.skipped.get("lme", []),
        "train_sessions_also_in_test_haystacks_non_evidence": len(train_sessions & test_hay),
        "test_streams_with_session_over_token_limit": oversize_test,
        "session_id_maps": {sid: lme_ids[sid] for sid in sorted(lme_ids)},
        "rule": "test = stratified by question_type (largest remainder), sha256 order within type; "
                "train = haystacks of non-test questions sharing NO session id with any test evidence session",
    }

    # ---- MemOps ----
    stems = sorted(p.stem for p in MEMOPS_DIR.glob("*.json"))
    topics = sorted({memops_topic(s) for s in stems})
    n_test_topics = round(len(topics) * args.memops_test_topic_share)
    test_topics = sorted(sorted(topics, key=lambda t: stable_key("memops_topic", t))[:n_test_topics])
    split_of = {t: ("test" if t in test_topics else "train") for t in topics}
    memops = load_memops(split_of=split_of)
    memops_train = pick([s for s in memops if s["stream_id"].startswith("memops_train-")], "memops",
                        args.memops_train_streams, check_fit=True)
    memops_test = [s for s in memops if s["stream_id"].startswith("memops_test-")]
    splits["memops"] = {
        "train_topics": [t for t in topics if split_of[t] == "train"], "test_topics": test_topics,
        "train": [s["stream_id"] for s in memops_train],
        "train_pool": sum(1 for s in memops if s["stream_id"].startswith("memops_train-")),
        "test": sorted(s["stream_id"] for s in memops_test),
        "train_operation_types": dict(Counter(s["stream_id"].split("_", 2)[-1] for s in memops_train)),
        "rule": "topic = file prefix (A01, ...); 20% of topics by sha256 order are test; every file of a test topic is test",
    }

    # ---- contract check on what we are about to write ----
    train_streams = rt_train + msc_train + cc_train + lme_train + memops_train
    train_ids = {s["stream_id"] for s in train_streams}
    kge7 = pd.read_parquet(out / "locomo_train_conv30_43_hist25_kge7.parquet")
    locomo_ids = set(kge7["extra_info"].apply(lambda e: str(e["stream_id"])))
    problems = split_violations(train_ids | locomo_ids, VALIDATION_STREAMS)
    if problems:
        raise RuntimeError(f"split contract violated: {problems}")

    # ---- sessions parquet ----
    base_sessions = pd.read_parquet(out / "locomo_sessions_with_hist25.parquet")
    eval_streams = rt_test + lme_test + memops_test
    new_rows = pd.DataFrame(session_rows(train_streams + eval_streams))
    clash = set(new_rows["stream_id"]) & set(base_sessions["stream_id"])
    if clash:
        raise RuntimeError(f"new stream ids collide with existing sessions: {sorted(clash)[:5]}")
    sessions_frame = pd.concat([base_sessions, new_rows], ignore_index=True).sort_values(["stream_id", "session_idx"])
    sessions_frame = sessions_frame.reset_index(drop=True)
    sessions_frame.to_parquet(paths["sessions"], index=False)
    print(f"sessions: {len(sessions_frame)} rows, {sessions_frame.stream_id.nunique()} streams -> {paths['sessions']}")

    # ---- training endpoint files ----
    stride = {"realtalk": 1, "msc": 1, "cchron": 1, "lme": args.long_stride, "memops": args.long_stride}
    groups = {"realtalk": rt_train, "msc": msc_train, "cchron": cc_train, "lme": lme_train, "memops": memops_train}
    per_source = {}
    for source, streams in groups.items():
        full = parallel_stage2(paths["sessions"], [s["stream_id"] for s in streams],
                               args.scratch / f"full_{source}.parquet", workers=args.workers)
        n_by_stream = {s["stream_id"]: len(s["sessions"]) for s in streams}
        keep = full["extra_info"].apply(
            lambda e: int(e["k"]) in endpoint_ks(n_by_stream[str(e["stream_id"])], 7, stride[source])
        )
        frame = renumber(sort_rows(full.loc[keep].reset_index(drop=True)))
        frame.to_parquet(paths[f"train_{source}"], index=False)
        per_source[source] = frame
        print(f"train {source}: {len(frame)} endpoint rows from {len(streams)} streams -> {paths[f'train_{source}']}")
    mix = pd.concat([kge7] + [renumber(per_source[s]) for s in groups], ignore_index=True)
    mix = renumber(mix)
    assert mix["extra_info"].apply(lambda e: e["questions"] == "[]").all(), "a training row carries questions"
    mix.to_parquet(paths["train_mix"], index=False)
    print(f"train mixture: {len(mix)} rows -> {paths['train_mix']}")

    # ---- eval files (validation-file format; questions on each stream's last row) ----
    questions = {}
    questions.update(realtalk_questions(rt_test_ids))
    questions.update(lme_questions(items, {st["stream_id"][len("lme_test-"):]: st["stream_id"] for st in lme_test}, lme_ids))
    questions.update(memops_questions([s["stream_id"][len("memops_test-"):] for s in memops_test]))
    for source, streams in (("realtalk", rt_test), ("lme", lme_test), ("memops", memops_test)):
        full = parallel_stage2(paths["sessions"], [s["stream_id"] for s in streams],
                               args.scratch / f"eval_{source}.parquet", workers=args.workers)
        n_by_stream = {s["stream_id"]: len(s["sessions"]) for s in streams}
        infos = []
        for info in full["extra_info"]:
            info = dict(info)
            sid = str(info["stream_id"])
            if int(info["k"]) == n_by_stream[sid] - 1:
                info["questions"] = json.dumps(questions[sid], ensure_ascii=False)
            infos.append(info)
        full = full.copy()
        full["extra_info"] = infos
        frame = renumber(sort_rows(full))
        frame.to_parquet(paths[f"eval_{source}"], index=False)
        print(f"eval {source}: {len(frame)} rows, {len(streams)} streams, "
              f"{sum(len(questions[s['stream_id']]) for s in streams)} questions -> {paths[f'eval_{source}']}")
    json.dump(questions, open(paths["eval_questions"], "w"), ensure_ascii=False, indent=1)

    json.dump(splits, open(paths["splits"], "w"), indent=1)
    print(f"splits -> {paths['splits']}")

    # ---- audit ----
    locomo_streams = {}
    for r in base_sessions.sort_values(["stream_id", "session_idx"]).itertuples():
        if r.stream_id in locomo_ids:
            locomo_streams.setdefault(r.stream_id, {"stream_id": r.stream_id, "sessions": [], "source": "locomo"})
            locomo_streams[r.stream_id]["sessions"].extend(json.loads(r.sessions))
    audit_sets = [
        ("LoCoMo train (26 existing)", list(locomo_streams.values())),
        ("REALTALK train", rt_train), ("REALTALK test", rt_test),
        ("MSC train (selected)", msc_train), ("MSC test (all)", msc_test),
        ("CC train (selected)", cc_train), ("CC test (200-stream sample)", cc_test_sample),
        ("LME-S train (selected)", lme_train), ("LME-S test", lme_test),
        ("MemOps train (selected)", memops_train), ("MemOps test", memops_test),
    ]
    audit = [audit_row(name, streams, count_tokens) for name, streams in audit_sets]

    def episode_tokens(frame, stream_map) -> int:
        total = 0
        for info in frame["extra_info"]:
            sessions = stream_map[str(info["stream_id"])]["sessions"]
            k = int(info["k"])
            total += count_tokens(render_sessions(sessions[max(0, k - 7): k + 1]))
        return total

    all_streams = {s["stream_id"]: s for s in train_streams}
    all_streams.update(locomo_streams)
    mix_rows = []
    frames = {"locomo (existing kge7)": kge7, **{f"{s}": per_source[s] for s in groups}}
    corpus = {"locomo (existing kge7)": list(locomo_streams.values()), **groups}
    for name, frame in frames.items():
        mix_rows.append({
            "source": name, "streams": frame["extra_info"].apply(lambda e: e["stream_id"]).nunique(),
            "endpoint_rows": len(frame), "row_share": f"{len(frame) / len(mix):.2f}",
            "corpus_tokens": sum(count_tokens(render_sessions(s["sessions"])) for s in corpus[name]),
            "episode_tokens": episode_tokens(frame, all_streams),
        })
    total_episode = sum(r["episode_tokens"] for r in mix_rows)
    total_corpus = sum(r["corpus_tokens"] for r in mix_rows)
    for r in mix_rows:
        r["episode_token_share"] = f"{r['episode_tokens'] / total_episode:.2f}"
        r["corpus_token_share"] = f"{r['corpus_tokens'] / total_corpus:.2f}"
        r["episode_tokens"] = f"{r['episode_tokens']:,}"
        r["corpus_tokens"] = f"{r['corpus_tokens']:,}"
    n_questions = {name: sum(len(questions[s["stream_id"]]) for s in streams)
                   for name, streams in (("REALTALK", rt_test), ("LME-S", lme_test), ("MemOps", memops_test))}
    qtype_counts = {name: dict(Counter(q["qtype"] for s in streams for q in questions[s["stream_id"]]))
                    for name, streams in (("REALTALK", rt_test), ("LME-S", lme_test), ("MemOps", memops_test))}
    no_evidence = {name: sum(1 for s in streams for q in questions[s["stream_id"]] if not q["evidence_ids"])
                   for name, streams in (("REALTALK", rt_test), ("LME-S", lme_test), ("MemOps", memops_test))}

    ex = {
        "REALTALK": [excerpt(rt_train[0], 2), excerpt(rt_train[3], 5)],
        "MSC": [excerpt(msc_train[0], 1), excerpt(msc_train[1], 2)],
        "Conversation Chronicles": [excerpt(cc_train[0], 1), excerpt(cc_train[1], 3)],
        "LongMemEval-S": [excerpt(lme_train[0], 3, 2), excerpt(lme_train[1], 10, 2)],
        "MemOps": [excerpt(memops_train[0], 4, 2), excerpt(memops_train[1], 12, 2)],
    }
    cols = ["set", "streams", "sessions_per_stream", "turns_per_session", "words_per_turn",
            "tokens_per_stream", "dated_share", "relative_gap_share", "speakers"]
    lines = [
        f"# Open memory mixture audit ({TAG})",
        "",
        "Built by `examples/memsp/open_memory_datasets.py --build-all`. Tokens = Qwen3-8B actor tokenizer over "
        "the sessions rendered as the writer reads them (`render_sessions`); words = whitespace tokens. "
        "`dated_share` = sessions whose timestamp the trainer parses to a calendar day "
        "(`search_proposer._session_date`); `relative_gap_share` = a non-empty, non-calendar timestamp "
        "(Conversation Chronicles gaps); the rest have an empty timestamp (rendered as 'unknown time').",
        "",
        "## Corpus statistics",
        "",
        markdown_table(audit, cols),
        "",
        "## Training mixture (`open_mix_train_" + TAG + ".parquet`)",
        "",
        "Endpoint rule: streams with > 7 sessions keep endpoints k >= 7 (as `filter_endpoint_rows.py`), "
        f"LME/MemOps every {args.long_stride}th (k = 7, {7 + args.long_stride}, ...); streams with <= 7 sessions "
        "(MSC, CC) keep the single endpoint k = n-1 (one episode over the whole conversation from an empty memory). "
        "`episode_tokens` = tokens of sessions [k-7, k] summed over the rows (what the writer reads per epoch).",
        "",
        markdown_table(mix_rows, ["source", "streams", "endpoint_rows", "row_share", "episode_tokens",
                                  "episode_token_share", "corpus_tokens", "corpus_token_share"]),
        "",
        f"Total rows: {len(mix)}.",
        "",
        "## Evaluation files (QA only here, never in training rows)",
        "",
        f"Questions per eval set: {n_questions}; qtypes: {qtype_counts}; questions with no resolvable "
        f"evidence span: {no_evidence}.",
        f"LME-S test streams containing a session above the writer limit ({session_limit} tokens): {oversize_test}.",
        "",
        "## Excerpts",
        "",
    ]
    for name, blocks in ex.items():
        lines += [f"### {name}", ""]
        for block in blocks:
            lines += ["```text", block, "```", ""]
    paths["audit"].write_text("\n".join(lines))
    print(f"audit -> {paths['audit']}")
    sys.stdout.flush()
    os._exit(0)  # pyarrow teardown abort on this cluster (see check_split_contract.py)


if __name__ == "__main__":
    main()
