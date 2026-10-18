"""Solver time-aid rule (2026-10-12 A/B): day offsets answer with the parenthesised date."""
from pathlib import Path

from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer

ROOT = Path(__file__).resolve().parents[1]


def test_rule_inserts_right_after_the_time_rule_exactly_once():
    system = MemSPRayTrainer.SOLVER_SYSTEM
    assert system.count(MemSPRayTrainer.TIME_ANSWER_RULE) == 1
    assert MemSPRayTrainer.TIME_AID_RULE not in system  # off by default
    with_rule = system.replace(
        MemSPRayTrainer.TIME_ANSWER_RULE,
        MemSPRayTrainer.TIME_ANSWER_RULE + MemSPRayTrainer.TIME_AID_RULE, 1,
    )
    assert with_rule.index(MemSPRayTrainer.TIME_AID_RULE) == (
        with_rule.index(MemSPRayTrainer.TIME_ANSWER_RULE) + len(MemSPRayTrainer.TIME_ANSWER_RULE)
    )
    rule = MemSPRayTrainer.TIME_AID_RULE
    assert "'yesterday'" in rule and "'last Friday'" in rule and "anchored form" in rule


def test_flag_is_wired_through_config_and_launcher():
    assert "solver_time_aid_rule: false" in (ROOT / "quarl" / "config" / "rl_config.yaml").read_text()
    launcher = (ROOT / "examples" / "memsp" / "train_s4_scratch.sh").read_text()
    assert "memsp.solver_time_aid_rule=${SOLVER_TIME_AID_RULE:-false}" in launcher
    trainer = (ROOT / "quarl" / "trainer" / "ppo" / "memsp_ray_trainer.py").read_text()
    assert 'mcfg.get("solver_time_aid_rule", False)' in trainer
