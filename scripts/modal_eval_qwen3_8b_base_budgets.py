"""Run Qwen3-8B Base 973-Q Locked-Test evaluations (budgets 0.18 & 0.25) in parallel on Modal.

Mirrors `scripts/launchers/eval_lockedtest_qwen3_8b_base_b018_b025.sh` verbatim,
executing both budget evaluations concurrently on separate 4x H200 containers.

Usage:
    modal run scripts/modal_eval_qwen3_8b_base_budgets.py
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import modal

APP_NAME = "memsp-qwen3-8b-base-budgets"
VOL_NAME = "memsp-eval-cache"
VOL_PATH = "/vol"

REPO_ROOT = "/opt/ssp/memory-self-play"
VERL_ROOT = "/opt/ssp/verl"
CONDA_ROOT = "/opt/miniconda3"
SSP_CONDA_ENV = "/opt/ssp/conda_env/ssp_upstream"
SSP_PYTHON = f"{SSP_CONDA_ENV}/bin/python"
VERL_COMMIT = "a970718ea525b161e1c5c4285e5f8e7ea7663813"
QWEN_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"

FLASH_ATTN_WHEEL_URL = (
    "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/"
    "flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl"
)
FLASHINFER_WHEEL_URL = (
    "https://github.com/flashinfer-ai/flashinfer/releases/download/v0.2.5/"
    "flashinfer_python-0.2.5+cu124torch2.6-cp38-abi3-linux_x86_64.whl"
)

LOCOMO_URL = "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"
LOCOMO_SHA256 = "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.4.1-devel-ubuntu22.04",
        add_python="3.11",
    )
    .apt_install(
        "git",
        "curl",
        "ca-certificates",
        "build-essential",
        "libnuma-dev",
        "procps",
    )
    .run_commands(
        # Lightweight deps for Modal's Python 3.11 worker process
        "python3 -m pip install --no-cache-dir huggingface_hub pandas pyarrow",
        # Install Miniconda and create the exact Python 3.10 SSP runtime from scripts/setup_ssp_env.sh
        f"curl -fsSL https://repo.anaconda.com/miniconda/Miniconda3-py310_24.11.1-0-Linux-x86_64.sh -o /tmp/miniconda.sh "
        f"&& bash /tmp/miniconda.sh -b -p {CONDA_ROOT} && rm -f /tmp/miniconda.sh",
        f"{CONDA_ROOT}/bin/conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main 2>/dev/null || true",
        f"{CONDA_ROOT}/bin/conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r 2>/dev/null || true",
        f"{CONDA_ROOT}/bin/conda create --prefix {SSP_CONDA_ENV} python=3.10 pip -y",
        # Pin exact veRL commit from scripts/setup_ssp_env.sh
        f"mkdir -p /opt/ssp && git clone https://github.com/volcengine/verl.git {VERL_ROOT}",
        f"git -C {VERL_ROOT} fetch origin {VERL_COMMIT} && git -C {VERL_ROOT} checkout --detach {VERL_COMMIT}",
        # Exact SSP Python 3.10 package pins from scripts/setup_ssp_env.sh
        f"{SSP_PYTHON} -m pip install --upgrade pip",
        f"{SSP_PYTHON} -m pip install "
        "numpy==1.26.4 torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 vllm==0.8.5",
        f"{SSP_PYTHON} -m pip install "
        "ray==2.43.0 transformers==4.55.0 PyYAML==6.0.1 "
        "fastapi==0.115.7 uvicorn==0.34.0 openai==1.60.1 "
        "tensorboardX==2.6.2.2 qwen_vl_utils==0.0.11 einops==0.8.0 "
        "sglang==0.4.6.post5 sgl_kernel==0.1.5 "
        "cuda-python==12.4.0 cuda-bindings==12.9.0 "
        "torch_memory_saver==0.0.6 torchao==0.11.0 "
        "pyarrow==20.0.0 optree==0.16.0 torchdata==0.11.0 "
        "math_verify==0.8.0 flashinfer-python==0.2.5 "
        "pandas==2.2.1 sentence-transformers==3.4.1 rank-bm25==0.2.2 "
        "pytest==8.1.1 "
        "accelerate==1.3.0 codetiming==1.4.0 datasets==3.2.0 "
        "hydra-core==1.3.2 peft==0.15.0 pybind11==2.12.0 "
        "pylatexenc==2.10 tensorboard==2.9.0 tensordict==0.6.2 "
        "wandb==0.19.8 prometheus-fastapi-instrumentator==7.0.2",
        f"{SSP_PYTHON} -m pip install --force-reinstall --no-deps {FLASH_ATTN_WHEEL_URL}",
        f"{SSP_PYTHON} -m pip install --force-reinstall --no-deps {FLASHINFER_WHEEL_URL}",
    )
    .env({"CONDA_EXE": f"{CONDA_ROOT}/bin/conda"})
    .add_local_dir(
        ".",
        remote_path=REPO_ROOT,
        ignore=[
            ".git",
            ".DS_Store",
            "outputs",
            "assets",
            "docs",
            "data/raw",
            "*.ipynb",
            "*.html",
            "program.md*",
            "test-results.csv",
            "__pycache__",
            "*.pyc",
        ],
    )
)


def _sys_prefix() -> str:
    return sys.prefix


@app.function(
    image=image,
    volumes={VOL_PATH: vol},
    cpu=8,
    memory=32 * 1024,
    timeout=3600,
)
def prepare_models_and_data() -> dict:
    """Verify SSP env, download models to volume, and build LoCoMo locked-test parquet."""
    vol.reload()

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{REPO_ROOT}:{VERL_ROOT}"
    env["SSP_WORKSPACE_ROOT"] = VOL_PATH
    env["SSP_REPO_ROOT"] = REPO_ROOT
    env["SSP_VERL_ROOT"] = VERL_ROOT
    env["SSP_CONDA_ENV"] = SSP_CONDA_ENV
    env["CONDA_EXE"] = f"{CONDA_ROOT}/bin/conda"
    env["SSP_HF_HOME"] = f"{VOL_PATH}/hf_home"
    env["SSP_MODEL_ROOT"] = f"{VOL_PATH}/models"
    env["SSP_CACHE_ROOT"] = "/tmp/ssp_cache"

    # 1. Verify SSP runtime matches exact pins (inside Python 3.10 conda env)
    subprocess.run(
        [SSP_PYTHON, f"{REPO_ROOT}/scripts/verify_ssp_env.py"],
        env=env,
        check=True,
    )

    hf_home = Path(VOL_PATH) / "hf_home"
    hf_hub = hf_home / "hub"
    models_root = Path(VOL_PATH) / "models"
    data_raw = Path(VOL_PATH) / "data" / "raw"
    data_streams = Path(VOL_PATH) / "data" / "streams"
    for p in (hf_hub, models_root, data_raw, data_streams):
        p.mkdir(parents=True, exist_ok=True)

    # 2. Download Qwen3-8B (exact HF hub cache layout) + BGE-large + BGE-small
    from huggingface_hub import snapshot_download

    qwen_snapshot = hf_hub / "models--Qwen--Qwen3-8B" / "snapshots" / QWEN_REVISION
    if not (qwen_snapshot / "config.json").is_file():
        print(f"Downloading Qwen/Qwen3-8B@{QWEN_REVISION} into {hf_hub} ...")
        downloaded = snapshot_download(
            repo_id="Qwen/Qwen3-8B",
            revision=QWEN_REVISION,
            cache_dir=str(hf_hub),
        )
        print(f"Downloaded Qwen3-8B to {downloaded}")
    else:
        print(f"Cached Qwen3-8B found at {qwen_snapshot}")
    assert (qwen_snapshot / "config.json").is_file(), f"Missing {qwen_snapshot}/config.json"

    for repo_id, local_name in (
        ("BAAI/bge-large-en-v1.5", "bge-large-en-v1.5"),
        ("BAAI/bge-small-en-v1.5", "bge-small-en-v1.5"),
    ):
        target = models_root / local_name
        if not (target / "config.json").is_file():
            print(f"Downloading {repo_id} into {target} ...")
            snapshot_download(repo_id=repo_id, local_dir=str(target))
        else:
            print(f"Cached {repo_id} found at {target}")
        assert (target / "config.json").is_file(), f"Missing {target}/config.json"

    # 3. Download locomo10.json and verify SHA256
    locomo_raw = data_raw / "locomo10.json"
    if not locomo_raw.is_file():
        subprocess.run(
            ["curl", "--fail", "--location", "--retry", "3", "--output", str(locomo_raw), LOCOMO_URL],
            check=True,
        )
    subprocess.run(
        ["sha256sum", "--check", "--status"],
        input=f"{LOCOMO_SHA256}  {locomo_raw}\n",
        text=True,
        check=True,
    )
    print(f"Verified locomo10.json SHA256: {LOCOMO_SHA256}")

    # 4. Build sessions parquet + stage4_small_writer_{train,val,test}.parquet
    sessions_pq = data_streams / "locomo_sessions.parquet"
    all_episodes_pq = data_streams / "stage4_all_streams.parquet"
    train_pq = data_streams / "stage4_small_writer_train.parquet"
    val_pq = data_streams / "stage4_small_writer_val.parquet"
    test_pq = data_streams / "stage4_small_writer_test.parquet"

    if not test_pq.is_file() or not sessions_pq.is_file():
        subprocess.run(
            [
                SSP_PYTHON,
                f"{REPO_ROOT}/examples/memsp/build_session_stream.py",
                "--input", str(locomo_raw),
                "--output", str(sessions_pq),
            ],
            env=env,
            cwd=REPO_ROOT,
            check=True,
        )
        subprocess.run(
            [
                SSP_PYTHON,
                f"{REPO_ROOT}/examples/memsp/build_stage2_dataset.py",
                "--sessions-parquet", str(sessions_pq),
                "--tokenizer", str(qwen_snapshot),
                "--output", str(all_episodes_pq),
            ],
            env=env,
            cwd=REPO_ROOT,
            check=True,
        )
        subprocess.run(
            [
                SSP_PYTHON,
                f"{REPO_ROOT}/examples/memsp/split_stage4_dataset.py",
                "--input", str(all_episodes_pq),
                "--train-streams", "locomo_conv-30,locomo_conv-43",
                "--val-streams", "locomo_conv-26,locomo_conv-49",
                "--train-output", str(train_pq),
                "--val-output", str(val_pq),
                "--test-output", str(test_pq),
            ],
            env=env,
            cwd=REPO_ROOT,
            check=True,
        )

    # Verify locked-test streams and question count
    import pandas as pd

    test_df = pd.read_parquet(test_pq)
    test_streams = sorted(
        {
            (x["stream_id"] if isinstance(x, dict) else json.loads(x)["stream_id"])
            for x in test_df["extra_info"]
        }
    )
    print(f"Locked-test parquet rows={len(test_df)}, streams={test_streams}")
    expected_streams = [
        "locomo_conv-41",
        "locomo_conv-42",
        "locomo_conv-44",
        "locomo_conv-47",
        "locomo_conv-48",
        "locomo_conv-50",
    ]
    assert test_streams == expected_streams, f"Unexpected test streams: {test_streams}"

    vol.commit()
    return {
        "qwen_snapshot": str(qwen_snapshot),
        "test_rows": len(test_df),
        "test_streams": test_streams,
    }


def _summarize_val_outputs(output_dir: Path) -> dict:
    """Parse val/step_0000.jsonl and writer summary if present."""
    val_dir = output_dir / "val"
    summary: dict = {"output_dir": str(output_dir), "val_files": []}
    if not val_dir.is_dir():
        return summary

    summary["val_files"] = sorted(p.name for p in val_dir.iterdir())
    jsonl_files = sorted(val_dir.glob("step_*.jsonl"))
    if jsonl_files:
        jsonl_path = jsonl_files[-1]
        rows = [json.loads(line) for line in jsonl_path.read_text().splitlines() if line.strip()]
        summary["jsonl_file"] = jsonl_path.name
        summary["num_rows"] = len(rows)
        if rows:
            scores = [float(r["score"]) for r in rows if "score" in r]
            if scores:
                summary["micro_f1"] = round(100.0 * sum(scores) / len(scores), 4)
            by_type: dict[str, list[float]] = {}
            for r in rows:
                qt = r.get("question_type") or r.get("qtype") or r.get("category") or "unknown"
                if "score" in r:
                    by_type.setdefault(str(qt), []).append(float(r["score"]))
            summary["by_qtype"] = {
                k: {"n": len(v), "f1": round(100.0 * sum(v) / len(v), 4)}
                for k, v in sorted(by_type.items())
            }

    for ws in sorted(val_dir.glob("*writer_summary*.json")):
        try:
            summary[ws.name] = json.loads(ws.read_text())
        except Exception as exc:
            summary[ws.name] = f"parse_error: {exc}"
    return summary


def _patch_verl_policy_loss_config() -> None:
    """Add the 4 cluster-patched policy_loss keys to veRL's Hydra struct config."""
    actor_yaml = Path(VERL_ROOT) / "verl" / "trainer" / "config" / "actor" / "actor.yaml"
    if actor_yaml.is_file():
        text = actor_yaml.read_text()
        if "loss_mode_roles:" not in text and "loss_mode:" in text:
            lines = text.splitlines(keepends=True)
            out = []
            for line in lines:
                out.append(line)
                if line.lstrip().startswith("loss_mode:"):
                    indent = line[: len(line) - len(line.lstrip())]
                    out.append(f'{indent}loss_mode_roles: ""\n')
                    out.append(f'{indent}loss_agg_mode_roles: ""\n')
                    out.append(f"{indent}gspo_clip_ratio_low: null\n")
                    out.append(f"{indent}gspo_clip_ratio_high: null\n")
            actor_yaml.write_text("".join(out))
            print(f"Patched {actor_yaml} with policy_loss keys", flush=True)

    actor_py = Path(VERL_ROOT) / "verl" / "workers" / "config" / "actor.py"
    if actor_py.is_file():
        text = actor_py.read_text()
        if "loss_mode_roles" not in text and "loss_mode: str" in text:
            lines = text.splitlines(keepends=True)
            out = []
            for line in lines:
                out.append(line)
                if "loss_mode: str" in line:
                    indent = line[: len(line) - len(line.lstrip())]
                    out.append(f'{indent}loss_mode_roles: str = ""\n')
                    out.append(f'{indent}loss_agg_mode_roles: str = ""\n')
                    out.append(f"{indent}gspo_clip_ratio_low: Optional[float] = None\n")
                    out.append(f"{indent}gspo_clip_ratio_high: Optional[float] = None\n")
            actor_py.write_text("".join(out))
            print(f"Patched {actor_py} with PolicyLossConfig fields", flush=True)

    optim_py = Path(VERL_ROOT) / "verl" / "workers" / "config" / "optimizer.py"
    if optim_py.is_file():
        text = optim_py.read_text()
        if "betas:" not in text and "weight_decay:" in text:
            lines = text.splitlines(keepends=True)
            out = []
            for line in lines:
                out.append(line)
                if "weight_decay:" in line:
                    indent = line[: len(line) - len(line.lstrip())]
                    out.append(f"{indent}betas: object = None\n")
            optim_py.write_text("".join(out))
            print(f"Patched {optim_py} with betas field", flush=True)

    # Avoid intermittent pyarrow==20.0.0 C++ ThreadPool exit SIGABRT in gVisor
    # on short-lived preflight parquet checkers (after stdout flush & success).
    for checker in (
        Path(REPO_ROOT) / "examples" / "memsp" / "check_train_val_stream_overlap.py",
        Path(REPO_ROOT) / "examples" / "memsp" / "check_split_contract.py",
    ):
        if checker.is_file():
            text = checker.read_text()
            if "os._exit(0)" not in text and 'if __name__ == "__main__":' in text:
                text = text.replace(
                    'if __name__ == "__main__":\n    main()',
                    'if __name__ == "__main__":\n    import os, sys\n    main()\n    sys.stdout.flush()\n    sys.stderr.flush()\n    os._exit(0)',
                )
                checker.write_text(text)
                print(f"Patched {checker.name} with clean exit", flush=True)


@app.function(
    image=image,
    volumes={VOL_PATH: vol},
    gpu="H200:4",
    cpu=32,
    memory=256 * 1024,
    timeout=3 * 3600,
)
def run_budget_eval(budget_ratio: float, run_name: str, slurm_job_id: int) -> dict:
    """Run one 973-Q locked-test evaluation for Qwen3-8B Base at `budget_ratio`."""
    vol.reload()
    _patch_verl_policy_loss_config()

    # Ensure hostname -s resolves to 127.0.0.1 for memory_server.py HTTP checks
    hostname_s = subprocess.check_output(["hostname", "-s"], text=True).strip()
    hosts_text = Path("/etc/hosts").read_text()
    if hostname_s not in hosts_text:
        with open("/etc/hosts", "a") as f:
            f.write(f"\n127.0.0.1 {hostname_s}\n")

    # Link volume data into repo data/ directory
    repo_data = Path(REPO_ROOT) / "data"
    repo_data.mkdir(parents=True, exist_ok=True)
    for sub in ("raw", "streams"):
        link_path = repo_data / sub
        if link_path.is_symlink() or link_path.exists():
            if link_path.is_symlink():
                link_path.unlink()
            else:
                shutil.rmtree(link_path)
        link_path.symlink_to(f"{VOL_PATH}/data/{sub}")

    local_out_root = Path("/tmp/ssp_outputs")
    local_out_root.mkdir(parents=True, exist_ok=True)
    local_cache_root = Path("/tmp/ssp_cache")
    local_cache_root.mkdir(parents=True, exist_ok=True)

    actor_path = f"{VOL_PATH}/hf_home/hub/models--Qwen--Qwen3-8B/snapshots/{QWEN_REVISION}"
    assert Path(actor_path, "config.json").is_file(), f"Missing actor: {actor_path}"

    env = os.environ.copy()
    # Runtime roots
    env.update({
        "SSP_WORKSPACE_ROOT": VOL_PATH,
        "SSP_REPO_ROOT": REPO_ROOT,
        "SSP_VERL_ROOT": VERL_ROOT,
        "SSP_CONDA_ENV": SSP_CONDA_ENV,
        "CONDA_EXE": f"{CONDA_ROOT}/bin/conda",
        "SSP_HF_HOME": f"{VOL_PATH}/hf_home",
        "SSP_MODEL_ROOT": f"{VOL_PATH}/models",
        "SSP_CACHE_ROOT": str(local_cache_root),
        "SSP_OUTPUT_ROOT": str(local_out_root),
        "SLURM_JOB_ID": str(slurm_job_id),
        # Avoid pyarrow==20.0.0 jemalloc/IO-thread exit SIGABRT in Modal gVisor containers
        "ARROW_DEFAULT_MEMORY_POOL": "system",
        "ARROW_IO_THREADS": "1",
        "MALLOC_ARENA_MAX": "4",
        # Exact env vars from scripts/launchers/eval_lockedtest_qwen3_8b_base_b018_b025.sh
        "QPROP_VALIDITY_REWARD": "0.3",
        "QPROP_ADV_PER_TYPE_STD": "true",
        "MULTI_SESSION_QGEN_FIXES_20261117": "true",
        "MULTI_SESSION_ORDER_TASK_ENV": "false",
        "MULTI_SESSION_ORDER_DATED_CANDIDATES": "8",
        "SELF_JUDGE_CHOICE_RULE": "true",
        "MULTI_SESSION_LIST_GATE_V_ADVISORY": "true",
        "MULTI_SESSION_PROPOSER_IN_EPISODE_MIN_FRACTION": "0.7",
        "MULTI_SESSION_VALID_QUESTIONS_PER_SESSION": "8",
        "MULTI_SESSION_PROPOSER_MAX_REFILL_ROUNDS": "2",
        "MULTI_SESSION_PROPOSER_REFILL_PER_SESSION": "true",
        "MULTI_SESSION_PROPOSER_REFILL_MAX_SLOTS": "64",
        "MULTI_SESSION_WRITER_RETURN_GAMMA": "0.25",
        "MULTI_SESSION_WRITER_QD_LOCAL_EDITS": "true",
        "MULTI_SESSION_RETENTION_EXAM_SLOTS": "64",
        "QPROP_REWARD": "between_branch",
        "MULTI_SESSION_QUESTION_TURN_ID_CONTRACT": "true",
        "MULTI_SESSION_LIST_RELATED_TURNS": "8",
        "MULTI_SESSION_LIST_LOOSE_GOLD": "true",
        "ANSWER_REWARD_LIST_ITEM_F1": "true",
        "MULTI_SESSION_MULTIHOP_LIST_SHARE": "0.75",
        "VALIDATION_REFERENCE_BUDGET_RATIO": "0.0",
        "MAX_ACTOR_CKPT_TO_KEEP": "1",
        "MAX_CRITIC_CKPT_TO_KEEP": "1",
        "WRITER_SIZE_COST_LAMBDA": "0.02",
        "WRITER_SIZE_COST_FREE_FILL": "0.85",
        "MULTI_SESSION_TEMPORAL_TIME_QUESTION_CONTRACT": "true",
        "MULTI_SESSION_LIST_SINGLE_SESSION_SALVAGE": "true",
        "STAGE4_QUOTA": "{single_hop:0.334,multi_hop:0.333,temporal:0.333}",
        "WRITER_SIZE_COST_NO_REFUND": "true",
        "WRITER_MEMORY_CITATIONS": "true",
        "WRITER_FOLLOWUP_THINK_FIRST": "true",
        "SOLVER_TASK_ANSWER_CONTRACT": "true",
        "SOLVER_SEARCH_EFFICIENCY_PENALTY": "0.0",
        # Model & inference settings
        "ACTOR_PATH": actor_path,
        "MAX_PROMPT_LENGTH": "32768",
        "MAX_RESPONSE_LENGTH": "8192",
        "WRITER_MAX_NEW_TOKENS": "8192",
        "ROLLOUT_TP": "2",
        "ULYSSES_SP": "2",
        "FREE_CACHE_ENGINE": "True",
        "ROLLOUT_GPU_MEM_UTIL": "0.40",
        "PPO_MAX_TOKEN_LEN_PER_GPU": "24576",
        "ROLLOUT_MAX_BATCHED_TOKENS": "32768",
        "SGLANG_MAX_RUNNING_REQUESTS": "128",
        "REF_PARAM_OFFLOAD": "true",
        "MEMORY_EMBEDDING_MODEL": f"{VOL_PATH}/models/bge-large-en-v1.5",
        "MEMORY_EMBEDDING_DEVICE": "cpu",
        "TOOL_TOPK": "36",
        # Official 973-Q Locked Test, Base model (no checkpoint resume)
        "VAL_ONLY": "True",
        "VAL_BEFORE_TRAIN": "True",
        "SPLIT_CONTRACT": "diagnostic",
        "TRAIN_FILE": f"{REPO_ROOT}/data/streams/stage4_small_writer_train.parquet",
        "SESSIONS_PARQUET": f"{REPO_ROOT}/data/streams/locomo_sessions.parquet",
        "VAL_FILE": f"{REPO_ROOT}/data/streams/stage4_small_writer_test.parquet",
        "FINAL_TEST_FILE": "",
        "VALIDATION_TRAIN_MONITOR_EVERY": "0",
        "VALIDATION_POST_RETRIEVAL_SYNTHESIS": "true",
        "VALIDATION_SYNTH_ALL_QTYPES": "true",
        "VALIDATION_SYNTH_GREEDY": "true",
        "RESUME_MODE": "disable",
        "TOTAL_STEPS": "1",
        "LOGGER": "console",
        "STAGED_SRC": REPO_ROOT,
        "PREFIX_BUDGET_RATIO": str(budget_ratio),
    })
    env.pop("RESUME_FROM_PATH", None)

    log_path = local_out_root / f"{run_name}.log"
    print(f"=== Starting {run_name} (budget={budget_ratio}) on host={hostname_s} ===", flush=True)

    status = -1
    val_metric_lines: list[str] = []
    try:
        with open(log_path, "w") as log_f:
            proc = subprocess.Popen(
                ["bash", f"{REPO_ROOT}/scripts/launch_real_training.sh", run_name, REPO_ROOT],
                env=env,
                cwd=REPO_ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                log_f.write(line)
                if any(
                    tok in line
                    for tok in (
                        "val/question_micro_f1",
                        "val/question_maj_f1",
                        "bank_oracle",
                        "REAL_TRAINING_RESULT",
                        "writer_valid",
                    )
                ):
                    val_metric_lines.append(line.strip())
            status = proc.wait()
    finally:
        # Persist outputs & logs to Modal Volume regardless of exit code
        vol_out_root = Path(VOL_PATH) / "outputs"
        vol_out_root.mkdir(parents=True, exist_ok=True)
        if log_path.is_file():
            shutil.copy2(log_path, vol_out_root / f"{run_name}.log")
        run_dir = local_out_root / run_name
        if run_dir.is_dir():
            dst = vol_out_root / run_name
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(
                run_dir,
                dst,
                ignore=shutil.ignore_patterns("triton_cache"),
            )
        vol.commit()

    summary = _summarize_val_outputs(local_out_root / run_name)
    summary["run_name"] = run_name
    summary["budget_ratio"] = budget_ratio
    summary["exit_code"] = status
    summary["metric_lines"] = val_metric_lines[-40:]
    if status != 0:
        raise RuntimeError(f"{run_name} exited with status={status}. Summary: {json.dumps(summary, indent=2)}")
    return summary


@app.function(
    image=image,
    volumes={VOL_PATH: vol},
    cpu=2,
    memory=4 * 1024,
    timeout=4 * 3600,
)
def run_all_parallel() -> dict:
    """Coordinator running on Modal: prep once, then fan out 0.18 and 0.25 in parallel."""
    print("Step 1/2: Preparing models & LoCoMo locked-test parquet on Modal volume...", flush=True)
    prep = prepare_models_and_data.remote()
    print("Prep complete:", json.dumps(prep, indent=2), flush=True)

    print("Step 2/2: Spawning budget 0.18 and 0.25 evaluations in PARALLEL on 2x (4x H200)...", flush=True)
    h018 = run_budget_eval.spawn(0.18, "test_q8b_base_budget018_lockedtest", 18001)
    h025 = run_budget_eval.spawn(0.25, "test_q8b_base_budget025_lockedtest", 25001)

    res018 = h018.get()
    res025 = h025.get()

    results = {"prep": prep, "budget_0.18": res018, "budget_0.25": res025}
    vol.reload()
    out_vol = Path(VOL_PATH) / "outputs" / "modal_q8b_base_b018_b025_results.json"
    out_vol.parent.mkdir(parents=True, exist_ok=True)
    out_vol.write_text(json.dumps(results, indent=2) + "\n")
    vol.commit()
    return results


@app.local_entrypoint()
def main():
    results = run_all_parallel.remote()
    print("\n================ FINAL RESULTS ================")
    print(json.dumps(results, indent=2))
    out_file = Path("outputs/modal_q8b_base_b018_b025_results.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved summary to {out_file}")
