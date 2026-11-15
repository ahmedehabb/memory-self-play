"""Open-domain proposer task (2026-10-31, ledger 348): prompt pieces only, session-only like single-hop."""
from quarl.memsp import search_proposer as sp


def test_open_domain_row_is_session_only_with_two_invented_demos():
    row = sp.build_search_proposer_row(window_id="w", stream_id="s", index=0, qtype="open_domain",
                                       focus_text="[c1] Mia: hi", focus_header="Asking date: x", episode_id="e")
    msgs = row["prompt"]
    assert [m["role"] for m in msgs] == ["system"] + ["user", "assistant"] * 3 + ["user"]
    assert sp.OPEN_DOMAIN_TASK in msgs[0]["content"] and "<search>" not in msgs[0]["content"]
    assert msgs[-1]["content"].endswith(sp.SESSION_REMINDER)
    demo_answers = [m["content"] for m in msgs if m["role"] == "assistant"]
    assert '"answer": "Likely yes; she volunteers at an animal shelter"' in demo_answers[0]
    assert '"answer": "Italy"' in demo_answers[1]
    # validation names must never appear in prompts (user rule: no real val data)
    text = "".join(m["content"] for m in msgs)
    assert not any(name in text for name in ("Caroline", "Melanie", "Evan", "Sam "))


def test_other_kinds_unchanged():
    for qtype in ("single_hop", "temporal", "multi_hop"):
        row = sp.build_search_proposer_row(window_id="w", stream_id="s", index=0, qtype=qtype,
                                           focus_text="x", focus_header="y", episode_id="e")
        assert sp.OPEN_DOMAIN_TASK not in row["prompt"][0]["content"]


def test_open_domain_is_a_schedulable_session_kind():
    import random

    from quarl.trainer.ppo import memsp_ray_trainer as T

    assert "open_domain" in T.SESSION_QTYPES and "open_domain" in T.TERMINAL_QTYPES
    quota = {"single_hop": 0.45, "multi_hop": 0.2, "temporal": 0.25, "open_domain": 0.1}
    feasible = set(T.SESSION_QTYPES) & set(quota)          # a one-session exam: no multi-hop
    from quarl.memsp.live_proposer import allocate_stage4_qtypes

    schedule = allocate_stage4_qtypes(quota, feasible, 40, random.Random(0))
    assert "open_domain" in schedule and "multi_hop" not in schedule


def test_config_accepts_an_open_domain_quota_override():
    """Ledger 364: o63 died at config load ("Key 'open_domain' is not in struct"); the default quota declares it at 0."""
    from pathlib import Path

    from omegaconf import OmegaConf

    cfg = OmegaConf.load(Path(__file__).resolve().parents[1] / "quarl/config/rl_config.yaml")
    OmegaConf.set_struct(cfg, True)
    quota = OmegaConf.select(cfg, "memsp.m7.stage4_quota")
    assert float(quota["open_domain"]) == 0.0
    # what Hydra does with memsp.m7.stage4_quota={...}: merge the dict into the struct node (keys must exist)
    override = OmegaConf.create({"memsp": {"m7": {"stage4_quota": {
        "single_hop": 0.45, "multi_hop": 0.2, "temporal": 0.25, "open_domain": 0.1}}}})
    merged = OmegaConf.merge(cfg, override)
    assert float(merged.memsp.m7.stage4_quota.open_domain) == 0.1
