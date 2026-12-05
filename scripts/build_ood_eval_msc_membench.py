#!/usr/bin/env python3
"""Build Table 2 OOD evaluation parquets for MSC-Self-Instruct and MemBench (FirstAgent).

Produces:
  - data/streams/ood_eval_msc_membench_sessions_20261205.parquet
      (superset of open_mix_sessions_20261102.parquet + MSC-Self-Instruct + MemBench sessions)
  - data/streams/ood_eval_msc_qa_test_20261205.parquet
      (500 dialogues x 5 sessions from MemGPT/MSC-Self-Instruct, 500 QA pairs)
  - data/streams/ood_eval_membench_test_20261205.parquet
      (160 dialogues stratified 20/category across 8 MemBench FirstAgent categories, 160 QA pairs)

Run from repo root:
  python scripts/build_ood_eval_msc_membench.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "examples/memsp"))

from open_memory_datasets import parallel_stage2, renumber, sort_rows  # noqa: E402

RAW = REPO / "data/raw"
STREAMS = REPO / "data/streams"
TAG = "20261205"

MEMBENCH_CATEGORIES = [
    ("simple", "single_hop"),
    ("aggregative", "multi_hop"),
    ("comparative", "multi_hop"),
    ("conditional", "multi_hop"),
    ("knowledge_update", "single_hop"),
    ("noisy", "single_hop"),
    ("post_processing", "multi_hop"),
    ("highlevel", "open_domain"),
]


def _approx_tokens(text: str) -> int:
    return max(1, int(round(len(text.split()) * 1.3)))


def _make_session_rows(stream_id: str, sessions: List[dict], source: str) -> List[dict]:
    n_sessions = len(sessions)
    n_turns = sum(len(s["turns"]) for s in sessions)
    n_tokens = sum(_approx_tokens(t["text"]) for s in sessions for t in s["turns"])
    rows = []
    for idx, sess in enumerate(sessions):
        rows.append(
            {
                "stream_id": stream_id,
                "session_idx": idx,
                "sessions": json.dumps([sess], ensure_ascii=False),
                "n_sessions": n_sessions,
                "n_turns": n_turns,
                "n_tokens": n_tokens,
                "source": source,
            }
        )
    return rows


def load_msc_self_instruct(max_items: int = 500):
    path = RAW / "msc_self_instruct/msc_self_instruct.jsonl"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Download with: huggingface-cli download --repo-type dataset "
            f"MemGPT/MSC-Self-Instruct --local-dir {path.parent}"
        )
    session_rows: List[dict] = []
    questions: Dict[str, List[dict]] = {}
    stream_ids: List[str] = []
    n_by_stream: Dict[str, int] = {}

    lines = path.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines[:max_items]):
        ex = json.loads(line)
        si = ex.get("self_instruct") or {}
        q_text = str(si.get("B") or "").strip()
        a_text = str(si.get("A") or "").strip()
        if not q_text or not a_text:
            continue

        sessions: List[dict] = []
        # Previous sessions (usually 4)
        for s_idx, prev in enumerate(ex.get("previous_dialogs") or [], start=1):
            turns = []
            for t_idx, turn in enumerate(prev.get("dialog") or []):
                txt = str(turn.get("text") or "").strip()
                if not txt:
                    continue
                spk = str(turn.get("id") or ("Speaker 1" if t_idx % 2 == 0 else "Speaker 2"))
                turns.append({"speaker": spk, "text": txt})
            if turns:
                sessions.append({"session_id": f"s{len(sessions) + 1}", "timestamp": "", "turns": turns})

        # Final session
        cur_turns = []
        for t_idx, turn in enumerate(ex.get("dialog") or []):
            txt = str(turn.get("text") or "").strip()
            if not txt:
                continue
            spk = str(turn.get("id") or ("Speaker 1" if t_idx % 2 == 0 else "Speaker 2"))
            cur_turns.append({"speaker": spk, "text": txt})
        if cur_turns:
            sessions.append({"session_id": f"s{len(sessions) + 1}", "timestamp": "", "turns": cur_turns})

        if not sessions:
            continue

        sid = f"mscqa_test-{i:04d}"
        stream_ids.append(sid)
        n_by_stream[sid] = len(sessions)
        session_rows.extend(_make_session_rows(sid, sessions, "msc_self_instruct"))
        questions[sid] = [
            {
                "q": q_text,
                "a": a_text,
                "qtype": "single_hop",
                "kind": "final",
                "distance": max(0, len(sessions) - 1),
                "evidence_ids": [],
                "source": "msc_self_instruct",
            }
        ]
    return stream_ids, n_by_stream, session_rows, questions


def load_membench_first_agent(per_category: int = 20):
    mb_dir = RAW / "membench/repo/MemData/FirstAgent"
    if not mb_dir.is_dir():
        raise FileNotFoundError(
            f"Missing {mb_dir}. Clone https://github.com/import-myself/Membench.git into {mb_dir.parents[1]}"
        )
    session_rows: List[dict] = []
    questions: Dict[str, List[dict]] = {}
    stream_ids: List[str] = []
    n_by_stream: Dict[str, int] = {}

    for cat, qtype in MEMBENCH_CATEGORIES:
        d = json.loads((mb_dir / f"{cat}.json").read_text(encoding="utf-8"))
        items = d[next(iter(d.keys()))]
        for item in items[:per_category]:
            tid = int(item.get("tid", 0))
            qa = item.get("QA") or {}
            q_text = str(qa.get("question") or "").strip()
            a_text = str(qa.get("answer") or "").strip()
            if not q_text or not a_text:
                continue

            raw_sessions = item.get("message_list") or []
            # Chunk mega-sessions (e.g. aggregative has 1 session of ~164 turns) into ~20-turn sessions
            normalized_raw: List[List[dict]] = []
            for s in raw_sessions:
                if len(s) > 40:
                    for start in range(0, len(s), 20):
                        normalized_raw.append(s[start : start + 20])
                else:
                    normalized_raw.append(s)

            sessions: List[dict] = []
            for s in normalized_raw:
                turns = []
                ts = ""
                for turn in s:
                    if not ts and turn.get("time"):
                        ts = str(turn["time"]).strip().strip("'")
                    u_msg = str(turn.get("user_message") or turn.get("user") or "").strip()
                    a_msg = str(turn.get("assistant_message") or turn.get("assistant") or "").strip()
                    if u_msg:
                        turns.append({"speaker": "User", "text": u_msg})
                    if a_msg:
                        turns.append({"speaker": "Assistant", "text": a_msg})
                if turns:
                    sessions.append({"session_id": f"s{len(sessions) + 1}", "timestamp": ts, "turns": turns})

            if not sessions:
                continue

            sid = f"membench_test-{cat}-{tid:04d}"
            stream_ids.append(sid)
            n_by_stream[sid] = len(sessions)
            session_rows.extend(_make_session_rows(sid, sessions, f"membench_{cat}"))
            questions[sid] = [
                {
                    "q": q_text,
                    "a": a_text,
                    "qtype": qtype,
                    "kind": "final",
                    "distance": max(0, len(sessions) - 1),
                    "evidence_ids": [],
                    "source": f"membench_{cat}",
                }
            ]
    return stream_ids, n_by_stream, session_rows, questions


import subprocess


def _resolve_tokenizer() -> str:
    import glob
    for pat in [
        str(REPO.parent / "hf_home/hub/models--Qwen--Qwen3-4B/snapshots/*"),
        str(REPO.parent / "hf_home/hub/models--Qwen--Qwen3-8B/snapshots/*"),
    ]:
        hits = sorted(glob.glob(pat))
        if hits:
            return hits[0]
    return "Qwen/Qwen3-4B"


def _build_eval_parquet(
    sessions_path: Path,
    stream_ids: List[str],
    n_by_stream: Dict[str, int],
    questions: Dict[str, List[dict]],
    out_path: Path,
    scratch_path: Path,
    workers: int = 8,
) -> None:
    from concurrent.futures import ThreadPoolExecutor

    tok_path = _resolve_tokenizer()
    chunks = [stream_ids[i::workers] for i in range(workers)]
    chunks = [c for c in chunks if c]
    parts = [scratch_path.with_suffix(f".part{i}.parquet") for i in range(len(chunks))]

    def _run(chunk, part):
        subprocess.run(
            [
                sys.executable,
                str(REPO / "examples/memsp/build_stage2_dataset.py"),
                "--sessions-parquet", str(sessions_path),
                "--stream-ids", ",".join(chunk),
                "--tokenizer", tok_path,
                "--pool", str(part.with_suffix(".no_pool.jsonl")),
                "--prefix-cache", str(part.with_suffix(".no_prefix_cache")),
                "--output", str(part),
            ],
            check=True,
        )

    with ThreadPoolExecutor(max_workers=len(chunks)) as pool:
        list(pool.map(lambda a: _run(a[0], a[1]), zip(chunks, parts)))

    full = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    for p in parts:
        p.unlink(missing_ok=True)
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
    frame.to_parquet(out_path, index=False)
    print(
        f"Wrote {out_path.name}: {len(frame)} rows, {len(stream_ids)} streams, "
        f"{sum(len(questions[s]) for s in stream_ids)} questions"
    )


def main() -> None:
    base_sessions_path = STREAMS / "open_mix_sessions_20261102.parquet"
    base_sessions = pd.read_parquet(base_sessions_path)

    msc_ids, msc_n, msc_rows, msc_qs = load_msc_self_instruct(max_items=500)
    mb_ids, mb_n, mb_rows, mb_qs = load_membench_first_agent(per_category=20)

    all_sessions = pd.concat(
        [base_sessions, pd.DataFrame(msc_rows), pd.DataFrame(mb_rows)],
        ignore_index=True,
    )
    sessions_out = STREAMS / f"ood_eval_msc_membench_sessions_{TAG}.parquet"
    all_sessions.to_parquet(sessions_out, index=False)
    print(
        f"Wrote {sessions_out.name}: {len(all_sessions)} session rows "
        f"(MSC-QA={len(msc_ids)} streams, MemBench={len(mb_ids)} streams)"
    )

    scratch_dir = REPO / "outputs/scratch_ood_build"
    scratch_dir.mkdir(parents=True, exist_ok=True)

    _build_eval_parquet(
        sessions_out,
        msc_ids,
        msc_n,
        msc_qs,
        STREAMS / f"ood_eval_msc_qa_test_{TAG}.parquet",
        scratch_dir / "msc_qa_stage2.parquet",
        workers=8,
    )
    _build_eval_parquet(
        sessions_out,
        mb_ids,
        mb_n,
        mb_qs,
        STREAMS / f"ood_eval_membench_test_{TAG}.parquet",
        scratch_dir / "membench_stage2.parquet",
        workers=8,
    )


if __name__ == "__main__":
    main()
