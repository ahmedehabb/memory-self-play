"""Writer working set past the prompt limit (2026-10-29, ledger 306).

When the whole memory does not fit data.max_prompt_length, the writer sees the writer_retrieval_topk entries most
related to the new session and then the most recent other entries, as many as fit, instead of the topk alone.
"""
from types import SimpleNamespace

from omegaconf import OmegaConf

from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer


def _trainer(max_prompt_length):
    trainer = object.__new__(MemSPRayTrainer)
    trainer.tokenizer = SimpleNamespace(encode=lambda text, add_special_tokens=False: text.split())
    trainer.writer_working_set = "full"
    trainer.writer_retrieval_topk = 2
    trainer._writer_dense_retriever = None
    trainer.config = OmegaConf.create({"data": {"max_prompt_length": max_prompt_length}})
    return trainer


def _entries(n):
    return [
        {"id": f"m{i}", "fact": f"Mia fact number {i}",
         "source_sessions": [{"session_id": "s1", "timestamp": "d"}], "history": []}
        for i in range(1, n + 1)
    ]


SESSION = {"session_id": "s2", "timestamp": "d2", "turns": [{"speaker": "Mia", "text": "fact number 3 changed"}]}


def test_fallback_fills_the_prompt_with_the_most_recent_other_entries(monkeypatch):
    import quarl.memsp.stage2_prompts as sp

    monkeypatch.setattr(sp, "WRITER_PROMPT_STYLE", "full_v3_all")
    entries = _entries(40)
    full, shown_all, whole = _trainer(10**6)._writer_messages(entries, [SESSION], 2500)
    assert whole and shown_all == 40
    full_tokens = sum(len(m["content"].split()) for m in full) + 32
    # room for the whole memory minus about ten entries
    trainer = _trainer(full_tokens - 60 + 256)
    messages, shown, whole = trainer._writer_messages(entries, [SESSION], 2500)
    assert not whole and 2 < shown < 40
    body = messages[-1]["content"]
    assert "[m40]" in body and "[m39]" in body  # the most recent ones fill the room
    assert sum(len(m["content"].split()) for m in messages) + 32 <= full_tokens - 60
    assert f"{shown} of them are shown below" in body


def test_fallback_without_room_keeps_the_most_related_entries_only(monkeypatch):
    import quarl.memsp.stage2_prompts as sp

    monkeypatch.setattr(sp, "WRITER_PROMPT_STYLE", "protocol")
    messages, shown, whole = _trainer(300)._writer_messages(_entries(5), [SESSION], 2500)
    assert not whole and shown == 2
