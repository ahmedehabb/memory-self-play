"""2026-10-25 (ledger 212): memsp.solver_task_answer_contract restates the <answer> contract in the live search task.

Untrained Qwen3-4B ends 37% of its post-retrieval analyses with prose and no <answer>; GRPO then removes the
analysis instead of the omission. Default on since 10-25 (ledger 214); only in the live search task.
"""
import yaml

from quarl.trainer.ppo import memsp_ray_trainer as T


def _assemble_body():
    src = open(T.__file__).read()
    body = src[src.index("    def _assemble_solver_branches("):]
    return body[: body.index("\n    def ", 10)]


def test_contract_text_names_the_answer_tags_and_the_search_alternative():
    text = T.MemSPRayTrainer.SOLVER_TASK_ANSWER_CONTRACT
    assert "<answer> and </answer>" in text and "search again" in text
    assert text.startswith("Your first action is a <search> call.")
    # true of the parser: only the tagged span is read as the answer
    assert "without <answer> gives no answer" in text


def test_appended_once_only_to_the_live_search_task():
    body = _assemble_body()
    assert body.count("self.SOLVER_TASK_ANSWER_CONTRACT") == 1
    i = body.index("user = self.SOLVER_SEARCH_TEMPLATE.format(")
    j = body.index("self.SOLVER_TASK_ANSWER_CONTRACT")
    k = body.index("user = self.SOLVER_TEMPLATE.format(")
    assert i < j < k  # inside the search_mode branch, before the fixed-memory branch


def test_default_on_in_config_and_launcher():
    # 2026-10-25 default (ledger 214): untrained 4B paired val +.024 +- .010; SOLVER_TASK_ANSWER_CONTRACT=false opts out
    cfg = yaml.safe_load(open("quarl/config/rl_config.yaml"))
    memsp = cfg.get("memsp", cfg)
    assert memsp["solver_task_answer_contract"] is True
    assert "memsp.solver_task_answer_contract=${SOLVER_TASK_ANSWER_CONTRACT:-true}" in open(
        "examples/memsp/train_s4_scratch.sh").read()
