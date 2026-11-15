"""2026-10-23: ULYSSES_SP knob of train_s4_scratch.sh (8B on 4x H100, ledger 183)."""
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "memsp" / "train_s4_scratch.sh"


def _token_block() -> str:
    text = SCRIPT.read_text()
    start = text.index("_memsp_request_token_cap=$(( MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH ))")
    end = text.index("ROLLOUT_TP=${ROLLOUT_TP:-2}", start)
    return text[start:end]


def _run(env: dict) -> subprocess.CompletedProcess:
    script = "set -u\n_memsp_gpu_mem_mib=81559\n" + _token_block() + 'echo "$PPO_MAX_TOKEN_LEN_PER_GPU $ULYSSES_SP"\n'
    return subprocess.run(["bash", "-c", script], env={"PATH": "/usr/bin:/bin", **env},
                          capture_output=True, text=True)


def test_sp_off_keeps_the_request_cap_per_gpu():
    out = _run({"MAX_PROMPT_LENGTH": "20480", "MAX_RESPONSE_LENGTH": "12288"})
    assert out.returncode == 0 and out.stdout.split() == ["32768", "1"]


def test_sp_splits_the_request_cap_over_the_sp_group():
    out = _run({"MAX_PROMPT_LENGTH": "20480", "MAX_RESPONSE_LENGTH": "12289", "ULYSSES_SP": "2"})
    assert out.returncode == 0 and out.stdout.split() == ["16385", "2"]


def test_sp_still_refuses_a_micro_batch_below_one_request():
    out = _run({"MAX_PROMPT_LENGTH": "20480", "MAX_RESPONSE_LENGTH": "12288", "ULYSSES_SP": "2",
                "PPO_MAX_TOKEN_LEN_PER_GPU": "16000"})
    assert out.returncode == 2 and "FATAL" in out.stderr


def test_sp_reaches_the_actor_config():
    assert "actor_rollout_ref.actor.ulysses_sequence_parallel_size=${ULYSSES_SP}" in SCRIPT.read_text()
