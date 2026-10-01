"""M1: dialog-stream preprocessor for MemSP.

Ingests conversational corpora with ALL benchmark QA stripped (training streams
must be unlabeled — the paper's core claim) and emits parquet rows of session
windows for stage-1 training:

  {stream_id, window_id, sessions: json([{session_id, timestamp, turns:[{speaker,text}]}]),
   n_sessions, n_turns, n_tokens, has_update_signal, source, meta}

Sources:
  locomo       data/raw/locomo10.json           (10 long streams, ~19-35 sessions each)
  longmemeval  data/raw/longmemeval/longmemeval_s.json  (haystack sessions per item)

Stage-1 slicing: sliding windows of 1-2 sessions. Windows whose text carries
update/supersession signals ("we're moving", "no longer", ...) are flagged —
they form the supersession audit set (plan M1.2).

Usage:
  python examples/memsp/preprocess_dialogs.py --sources locomo longmemeval \
      --window-sizes 1 2 --output data/streams/stage1_windows.parquet
"""

import argparse
import json
import re
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]

UPDATE_SIGNALS = re.compile(
    r"\b(no longer|not anymore|any ?more|instead of|used to|moved to|moving to|we're moving|"
    r"changed (my|our|jobs?|plans?)|new (job|place|apartment|house|city|phone)|"
    r"switched|broke up|got (married|engaged|divorced|promoted|fired)|quit|"
    r"now (i|we) (live|work)|renamed|updated?)\b",
    re.IGNORECASE,
)


def load_locomo(path: Path):
    """LoCoMo: conversation.session_k lists of {speaker, dia_id, text, blip_caption?}. QA dropped.

    2026-09-01: the `[shared photo: {caption}]` bracket format is a live
    detection anchor elsewhere (`live_proposer._SHARED_PHOTO_RE`, plus
    proposer prompt text warning about this exact caption) -- kept intact
    on purpose. What changed is the misleading suffix: "shared photo"
    alone asserts the speaker deliberately shared an image AND primes the
    writer/proposer to identify whoever the caption describes as the
    speaker. BLIP only describes the pixels; it has no access to who sent
    the message or who (if anyone) is pictured. A caption like "a man
    doing a squat" says nothing about whether that man is the speaker,
    someone else, or a stock photo -- identity/ownership must come from
    the dialogue text itself, never inferred from the caption alone.
    """
    streams = []
    for sample in json.load(open(path)):
        conv = sample["conversation"]
        sessions, k = [], 1
        while f"session_{k}" in conv:
            turns = []
            for t in conv[f"session_{k}"] or []:
                text = t.get("text") or ""
                if t.get("blip_caption"):
                    # 2026-09-30: caption only. The 130-char epistemic disclaimer
                    # that used to follow it was 18% of all training turn text
                    # (1,226 photo turns), polluted the multi-hop search index,
                    # and validation/test rows never carried it. The rule itself
                    # lives once in the role prompts (stage2_prompts PHOTO
                    # CAPTIONS ARE NOT IDENTITY EVIDENCE; live_proposer).
                    text = f"{text} [shared photo: {t['blip_caption']}]".strip()
                turns.append({"speaker": t["speaker"], "text": text})
            if turns:
                sessions.append({
                    "session_id": f"s{k}",
                    "timestamp": conv.get(f"session_{k}_date_time", ""),
                    "turns": turns,
                })
            k += 1
        if sessions:
            streams.append({"stream_id": f"locomo_{sample['sample_id']}", "sessions": sessions, "source": "locomo"})
    return streams


def load_longmemeval(path: Path):
    """LongMemEval: each item carries haystack_sessions/haystack_dates/haystack_session_ids.

    Sessions are heavily shared across items; dedupe globally by session id and
    stitch each item's haystack into one stream keyed by the item. QA fields are
    NOT read at all — only the haystacks. Turns have {role, content}.
    """
    items = json.load(open(path))
    streams, seen_session_sets = [], set()
    for it in items:
        sids = tuple(it.get("haystack_session_ids") or [])
        if not sids or sids in seen_session_sets:
            continue
        seen_session_sets.add(sids)
        sessions = []
        for sid, date, sess in zip(sids, it.get("haystack_dates") or [], it.get("haystack_sessions") or []):
            turns = [
                {"speaker": "user" if m.get("role") == "user" else "assistant", "text": m.get("content") or ""}
                for m in sess
                if m.get("content")
            ]
            if turns:
                sessions.append({"session_id": str(sid), "timestamp": str(date), "turns": turns})
        if sessions:
            streams.append({"stream_id": f"lme_{it['question_id']}", "sessions": sessions, "source": "longmemeval"})
    return streams


def n_tokens(sessions) -> int:
    return sum(len((t["text"] or "").split()) for s in sessions for t in s["turns"])


def make_windows(streams, window_sizes, max_window_tokens):
    rows = []
    seen = set()  # LongMemEval shares sessions across haystacks; dedupe windows globally
    for st in streams:
        sess = st["sessions"]
        for w in window_sizes:
            for i in range(0, len(sess) - w + 1, w):  # non-overlapping per window size
                win = sess[i : i + w]
                # LongMemEval session ids are globally unique and shared across haystacks;
                # LoCoMo ids (s1, s2, ...) are only unique within a stream
                key = tuple(s["session_id"] for s in win)
                if st["source"] != "longmemeval":
                    key = (st["stream_id"],) + key
                if key in seen:
                    continue
                seen.add(key)
                toks = n_tokens(win)
                if toks == 0 or toks > max_window_tokens:
                    continue
                text_blob = " ".join(t["text"] for s in win for t in s["turns"])
                rows.append({
                    "stream_id": st["stream_id"],
                    "window_id": f"{st['stream_id']}_w{w}_{i}",
                    "sessions": json.dumps(win, ensure_ascii=False),
                    "n_sessions": len(win),
                    "n_turns": sum(len(s["turns"]) for s in win),
                    "n_tokens": toks,
                    "has_update_signal": bool(UPDATE_SIGNALS.search(text_blob)),
                    "source": st["source"],
                    "meta": json.dumps({"session_ids": [s["session_id"] for s in win],
                                        "window_size": w, "start_index": i}),
                })
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sources", nargs="+", default=["locomo"], choices=["locomo", "longmemeval"])
    p.add_argument("--locomo-path", default=str(REPO / "data/raw/locomo10.json"))
    p.add_argument("--longmemeval-path", default=str(REPO / "data/raw/longmemeval/longmemeval_s"))
    p.add_argument("--window-sizes", nargs="+", type=int, default=[1, 2])
    p.add_argument("--max-window-tokens", type=int, default=6000)
    p.add_argument("--output", default=str(REPO / "data/streams/stage1_windows.parquet"))
    args = p.parse_args()

    streams = []
    if "locomo" in args.sources:
        streams += load_locomo(Path(args.locomo_path))
    if "longmemeval" in args.sources:
        streams += load_longmemeval(Path(args.longmemeval_path))

    rows = make_windows(streams, args.window_sizes, args.max_window_tokens)
    df = pd.DataFrame(rows)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)

    print(f"streams: {len(streams)}  windows: {len(df)}  -> {out}")
    print(df.groupby(["source", "n_sessions"]).size())
    print("update-flagged windows:", int(df.has_update_signal.sum()))
    print("token-length histogram:")
    print(df.n_tokens.describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9, 0.99]))


if __name__ == "__main__":
    main()
