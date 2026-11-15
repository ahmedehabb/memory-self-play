import asyncio
import logging
import math
import os
import warnings
from contextlib import contextmanager
from functools import partial

if os.environ.get("TRITON_CACHE_DIR"):
    # torch._inductor.triton_bundler.TritonBundler.read_and_emit does a raw
    # os.replace(tmp_dir, directory) into this path. os.replace cannot
    # atomically overwrite a non-empty directory, so when this node's
    # several colocated FSDP+SGLang WorkerDict ranks compile the same
    # kernel around the same time and race to materialize the same cache
    # key, the loser gets FileExistsError and the whole step dies (seen on
    # smoke_gate_20260829_013: identical to the well-known multi-rank
    # torch.compile-on-shared-cache-dir race). This is a separate cache
    # from triton's own pluggable CacheManager -- sglang's
    # maybe_set_triton_cache_manager()/TRITON_CACHE_MANAGER fix (verl's
    # sglang_rollout.py) does not cover it. Fixed the same way: give every
    # OS process (one per GPU rank in this colocated hybrid engine) its own
    # subdirectory, keyed by pid, before anything imports triton/inductor.
    os.environ["TRITON_CACHE_DIR"] = os.path.join(
        os.environ["TRITON_CACHE_DIR"], f"pid{os.getpid()}"
    )

import torch
import torch.distributed
import verl.utils.torch_functional as verl_F
from verl.utils.debug import log_gpu_memory_usage
from verl.utils.device import get_device_name
from verl.utils.fs import copy_to_local
from verl.workers.fsdp_workers import (
    ActorRolloutRefWorker,
)
from verl.single_controller.base.decorator import (
    Dispatch,
    register,
)

from quarl.utils.patch.chat_template import switch_apply_chat_template

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


# 2026-11-07 (ledger 436): CPU offload copies GPU -> host with non_blocking=True, so every offloaded tensor lands in
# torch's caching PINNED host allocator (power-of-two blocks, never returned). On 483129 (H100, 256 GB job cap) each
# WorkerDict held 55.6 GB of pinned /dev/zero mappings (202 blocks) for ~24 GB of shard + Adam state, and qd66,
# qg67 (s8), qg68 (s6) and u66 (s43) were cgroup-OOM-killed. A blocking copy puts the same values in ordinary host
# memory of the exact size; loading back is unchanged. Numerics are identical; only H100 lanes offload.
@torch.no_grad()
def _offload_fsdp_model_to_cpu_sync(model, empty_cache: bool = True):
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp._runtime_utils import _lazy_init
    from verl.utils.device import get_torch_device
    from verl.utils.fsdp_utils import fsdp_version

    if fsdp_version(model) == 2:
        for param in model.parameters():
            param.data = param.data.to(torch.device("cpu"), non_blocking=False)
    else:
        assert isinstance(model, FSDP)
        _lazy_init(model, model)
        assert model._is_root, "Only support root model offloading to CPU"
        for handle in model._all_handles:
            if handle._offload_params:
                continue
            flat_param = handle.flat_param
            handle.flat_param_to(torch.device("cpu"), non_blocking=False)
            flat_param._local_shard = flat_param.data
    if empty_cache:
        get_torch_device().empty_cache()


@torch.no_grad()
def _offload_fsdp_optimizer_sync(optimizer):
    if not optimizer.state:
        return
    for param_group in optimizer.param_groups:
        for param in param_group["params"]:
            state = optimizer.state[param]
            for key, value in state.items():
                if isinstance(value, torch.Tensor):
                    state[key] = value.to("cpu", non_blocking=False)


def install_sync_cpu_offload() -> None:
    """Route veRL's offload helpers (module attributes and the names fsdp_workers imported) to the blocking copies."""
    import verl.utils.fsdp_utils as fsdp_utils
    import verl.workers.fsdp_workers as fsdp_workers

    for module in (fsdp_utils, fsdp_workers):
        module.offload_fsdp_model_to_cpu = _offload_fsdp_model_to_cpu_sync
        module.offload_fsdp_optimizer = _offload_fsdp_optimizer_sync


install_sync_cpu_offload()


def ensure_current_event_loop():
    """Return a loop for synchronous veRL sharding-manager entry points.

    Alibaba SSP's pinned veRL revision calls ``asyncio.get_event_loop()``
    from a synchronous Ray worker thread.  Current uvloop policies no longer
    create that loop implicitly, so establish it explicitly when absent.
    """
    try:
        return asyncio.get_event_loop()
    except RuntimeError as error:
        if "There is no current event loop" not in str(error):
            raise
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        return loop


@contextmanager
def maybe_pause_scheduler_step(scheduler, *, advance: bool):
    """Suppress one upstream scheduler ``step`` call when ``advance`` is false.

    VERL advances the actor scheduler at the end of every ``update_actor``.
    MemSP calls that method once per active role even though all roles share one
    policy and belong to one outer iteration.  Temporarily shadowing only the
    ``step`` method preserves the upstream update implementation and LR logging
    while letting the trainer select the one role that closes the iteration.
    """

    if advance or scheduler is None:
        yield
        return
    had_instance_step = "step" in getattr(scheduler, "__dict__", {})
    previous_instance_step = getattr(scheduler, "__dict__", {}).get("step")
    scheduler.step = lambda *args, **kwargs: None
    try:
        yield
    finally:
        if had_instance_step:
            scheduler.step = previous_instance_step
        else:
            del scheduler.step


@contextmanager
def scaled_role_lr(optimizer, scale: float):
    """Run one role's update at ``scale`` x the current learning rate (2026-10-31, ledger 347).

    All roles share one optimizer, so a smaller dose for one role (e.g. the proposer, whose updates drift its
    questions off the validation distribution) is a temporary scale of every parameter group's lr. Afterwards a
    group still at the scaled value is restored; a group the scheduler already reset (its step closes the outer
    iteration) is left as the scheduler set it.
    """
    scale = float(scale)
    if optimizer is None or scale == 1.0:
        yield
        return
    if scale <= 0:
        raise ValueError("role lr scale must be > 0")
    saved = [group["lr"] for group in optimizer.param_groups]
    for group, lr in zip(optimizer.param_groups, saved):
        group["lr"] = lr * scale
    try:
        yield
    finally:
        for group, lr in zip(optimizer.param_groups, saved):
            if group["lr"] == lr * scale:
                group["lr"] = lr


def policy_distance_metrics(
    old_log_probs: torch.Tensor,
    new_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    *,
    token_clip: tuple = (0.2, 0.285),
    seq_clip: tuple = (3e-4, 4e-4),
) -> dict:
    """Distance of the updated policy from the behavior policy on stored rows (2026-10-11).

    ``old_log_probs`` are the behavior (rollout) log-probs captured before any
    update; ``new_log_probs`` the same tokens recomputed after the role's own
    optimizer step(s). Returns per-token sums and counts (so ranks can be reduced
    exactly) plus per-sequence mean log-ratios: k1 = old - new, k3 = (r - 1) - log r
    (r = new/old; low-variance KL(old || new)), the token share outside the PPO
    ratio window and the sequence share outside the GSPO window.
    """
    mask = response_mask.to(new_log_probs.dtype)
    log_ratio = (new_log_probs - old_log_probs) * mask
    ratio = torch.exp(log_ratio)
    tokens = mask.sum()
    k1 = ((old_log_probs - new_log_probs) * mask).sum()
    k3 = (((ratio - 1.0) - log_ratio) * mask).sum()
    outside = ((ratio < 1.0 - token_clip[0]) | (ratio > 1.0 + token_clip[1])).to(mask.dtype) * mask
    lengths = mask.sum(-1).clamp(min=1.0)
    seq_log_ratio = log_ratio.sum(-1) / lengths
    seq_ratio = torch.exp(seq_log_ratio)
    seq_out = ((seq_ratio < 1.0 - seq_clip[0]) | (seq_ratio > 1.0 + seq_clip[1])).to(mask.dtype)
    # 2026-11-02 (ledger 393): k3 = (r - 1) - log r is unbounded in r, so ONE token whose probability rose by e^17
    # gave r63 step 5 post_update_kl_k3 = 1354.8 while k1 was .020 and the p90 sequence |log r| .052. These two
    # separate a single heavy-tail token (a rollout/trainer log-prob mismatch) from a real policy jump.
    abs_lr = log_ratio.abs() * mask
    return {
        "token_abs_log_ratio_max": float(abs_lr.max()) if abs_lr.numel() else 0.0,
        "far_token_sum": float((abs_lr > 2.0).to(mask.dtype).sum()),
        "tokens": float(tokens),
        "k1_sum": float(k1),
        "k3_sum": float(k3),
        "token_clip_sum": float(outside.sum()),
        "seq_clip_sum": float(seq_out.sum()),
        "seqs": float(seq_log_ratio.numel()),
        "seq_abs_log_ratio": seq_log_ratio.abs().detach().float().cpu().tolist(),
    }


def role_update_minibatch_size(
    local_batch_size: int,
    configured_minibatch_size: int,
    micro_batch_size: int,
    *,
    full_role_batch_update: bool,
    role_optimizer_steps: int = 1,
) -> int:
    """Choose the local actor mini-batch size for one dispatched role batch.

    An equal-role update gives each role a ceiling of
    ``role_optimizer_steps`` mini-batches regardless of how many rows it
    retained. That prevents roles with more trajectory volume from implicitly
    buying more optimizer steps. Very small/indivisible batches may take fewer
    steps because upstream uses one constant split size; all rows are retained.

    ``role_optimizer_steps=1`` (the historical behavior) accumulates the entire
    role batch into a single step.  That made the equal-role guarantee true but
    also capped an entire run at one update per role per PPO epoch -- with
    ``ppo_epochs=1`` and ``total_steps=60`` that is 60 optimizer steps for the
    whole run, and every ablation in the pre-2026-08-03 ledger was run that way.
    Equal steps and enough steps are independent requirements; this parameter
    separates them instead of forcing 1.
    """
    if not full_role_batch_update:
        return configured_minibatch_size
    if local_batch_size <= 0:
        raise ValueError("a full-role update requires a non-empty local batch")
    if micro_batch_size <= 0 or local_batch_size % micro_batch_size:
        raise ValueError(
            "full-role local batch must be divisible by the actor micro-batch size"
        )
    steps = max(1, int(role_optimizer_steps))
    # Each mini-batch must stay a whole number of micro-batches, so the number
    # of micro-batches -- not rows -- is what gets divided. Use ceil here:
    # floor can create MORE optimizer calls than requested for an indivisible
    # retained batch (e.g. 21 rows, target 4 -> split size 5 -> five calls).
    # Ceil preserves every row while treating the setting as a hard ceiling.
    n_micro = local_batch_size // micro_batch_size
    micro_per_step = max(1, math.ceil(n_micro / steps))
    return micro_per_step * micro_batch_size


_ROLE_SHUFFLE_SEED = {"writer": 1, "qproposer": 2, "solver": 3}


def shuffle_role_rows(data, outer_step: int, role: str, rank: int = 0) -> None:
    """Shuffle a rank's role rows in place before they are split into optimizer steps.

    2026-10-10: veRL splits the role batch into contiguous mini-batches and the
    role batch is concatenated episode by episode, so each of a role's optimizer
    steps saw only a few episodes. Advantages are already computed per row, so
    the order is free; a deterministic seed per (step, role, rank) keeps runs
    reproducible.
    """
    n = len(data)
    if n < 2:
        return
    seed = max(0, int(outer_step)) * 1009 + _ROLE_SHUFFLE_SEED.get(str(role), 0) * 101 + int(rank)
    data.reorder(torch.randperm(n, generator=torch.Generator().manual_seed(seed)))


def count_applied_optimizer_steps(grad_norms, skip_threshold=None) -> int:
    """Mirror the actor's finite/threshold gates for dashboard accounting."""
    if not isinstance(grad_norms, (list, tuple)):
        grad_norms = [grad_norms]
    return sum(
        math.isfinite(float(value))
        and (skip_threshold is None or float(value) <= float(skip_threshold))
        for value in grad_norms
    )


def count_optimizer_step_attempts(grad_norms) -> int:
    """Count optimizer calls from the per-mini-batch gradient-norm record."""
    if isinstance(grad_norms, (list, tuple)):
        return len(grad_norms)
    return 1 if grad_norms is not None else 0


def gradient_fingerprint(parameters, max_samples: int = 8192):
    """Deterministically sample a bounded sketch of the current local gradient shard.

    Exact full-gradient retention is prohibitive for an 8B FSDP actor. Sampling
    evenly over the flattened local shard gives a small, role-comparable vector
    from which a distributed approximate cosine can be computed.
    """
    grads = [parameter.grad.detach().reshape(-1) for parameter in parameters
             if parameter.grad is not None and parameter.grad.numel()]
    if not grads or max_samples <= 0:
        return None
    total = sum(grad.numel() for grad in grads)
    stride = max(1, math.ceil(total / max_samples))
    sampled = []
    offset = 0
    remaining = max_samples
    for grad in grads:
        start = (-offset) % stride
        if start < grad.numel() and remaining:
            values = grad[start::stride][:remaining].to(dtype=torch.float32)
            sampled.append(values)
            remaining -= values.numel()
        offset += grad.numel()
        if remaining <= 0:
            break
    return torch.cat(sampled) if sampled else None


def fingerprint_cosine_parts(current: torch.Tensor, previous: torch.Tensor):
    """Local dot/norm components; callers all-reduce before forming cosine."""
    n = min(current.numel(), previous.numel())
    if n == 0:
        return 0.0, 0.0, 0.0
    left = current[:n].float()
    right = previous[:n].float()
    return (
        float(torch.dot(left, right)),
        float(torch.dot(left, left)),
        float(torch.dot(right, right)),
    )


class QuarkActorRolloutRefWorker(ActorRolloutRefWorker):
    # Temporary diagnostic (same investigation as update_actor's memory log
    # below): traces every SGLang generate_sequences call's device memory
    # across one full training step, to test whether SGLang's own KV-cache
    # pool (the ~28GB not tracked by torch.cuda.memory_reserved -- see
    # program.md 2026-08-29 "smoke gate 020" entry) grows across the many
    # sequential rollout calls one step makes (node extraction, edge
    # discovery/challenge/necessity, solver, writer, writer review, ...)
    # rather than staying flat between calls. `torch.cuda.memory_allocated`
    # already proved Python/PyTorch tensors are released correctly between
    # calls (0.03GB right before the writer update) -- this checks the
    # separate, SGLang-managed footprint the same way `update_actor`'s log
    # already checks the FSDP/PyTorch side. Remove once root-caused; see
    # program.md 2026-08-29 entries.
    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def generate_sequences(self, prompts):
        phase = prompts.meta_info.get("phase", "unknown")
        log_gpu_memory_usage(
            f"Before generate_sequences (phase={phase}, rows={len(prompts)})",
            logger=logger, level=logging.INFO, rank=None,
        )
        output = super().generate_sequences(prompts)
        log_gpu_memory_usage(
            f"After generate_sequences (phase={phase}, rows={len(prompts)})",
            logger=logger, level=logging.INFO, rank=None,
        )
        return output

    # Keep the dispatch contract used by Alibaba-Quark/SSP's verified veRL
    # revision.  The later named-mesh helper arrived together with a SGLang
    # weight-sync refactor requiring an incompatible 0.4.9/Torch-2.7 stack.
    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def update_actor(self, data):
        """Optionally reduce a complete role batch to one optimizer step.

        Dispatch has already split the global DataProto evenly over actor
        workers, so ``len(data)`` is the correct per-rank mini-batch size.
        Restore the configured value after the call so non-MemSP and explicit
        ablation updates keep their original behavior.
        """
        full_role_batch = bool(data.meta_info.get("full_role_batch_update", False))
        configured = self.actor.config.ppo_mini_batch_size
        micro = self.actor.config.ppo_micro_batch_size_per_gpu
        # 2026-10-23: under Ulysses SP, super().update_actor all-gathers the SP group's rows before
        # update_policy splits them, so each rank's update sees len(data) * sp rows. Sizing from
        # len(data) split every role update into sp optimizer steps; the second ran off-policy and
        # GSPO clipped ~90% of its solver rows (every SP=2 run of 10-23, ledger 199).
        sp_size = int(getattr(self, "ulysses_sequence_parallel_size", 1) or 1)
        selected = role_update_minibatch_size(
            len(data) * sp_size,
            configured,
            micro,
            full_role_batch_update=full_role_batch,
            role_optimizer_steps=int(data.meta_info.get("role_optimizer_steps", 1)),
        )
        self.actor.config.ppo_mini_batch_size = selected
        advance_lr_scheduler = bool(
            data.meta_info.get("advance_lr_scheduler", True)
        )
        probe_alignment = bool(data.meta_info.get("gradient_alignment_probe", False))
        role = str(data.meta_info.get("memsp_role", "unknown"))
        outer_step = int(data.meta_info.get("global_steps", -1))
        captured_fingerprints = []
        original_optimizer_step = self.actor._optimizer_step
        if probe_alignment:
            max_samples = int(data.meta_info.get("gradient_alignment_samples", 8192))

            def _optimizer_step_with_fingerprint():
                fingerprint = gradient_fingerprint(
                    self.actor.actor_module.parameters(), max_samples=max_samples
                )
                if fingerprint is not None:
                    captured_fingerprints.append(fingerprint.cpu())
                return original_optimizer_step()

            self.actor._optimizer_step = _optimizer_step_with_fingerprint
        # Temporary diagnostic for the graph-architecture smoke-gate OOM at
        # this exact call (smoke_gate_20260829_016/017: writer update dies
        # with SIGKILL after gpu_memory_utilization=0.25->0.15 made no
        # difference, ruling out the static SGLang KV-cache reservation as
        # the cause) -- logs every rank's actual GPU memory immediately
        # before/after the real forward+backward+optimizer call, to see
        # where the peak actually is instead of guessing further. Remove
        # once root-caused; see program.md 2026-08-29 entries.
        log_gpu_memory_usage(
            f"Before update_actor (role={role}, rows={len(data)})",
            logger=logger, level=logging.INFO, rank=None,
        )
        shuffle_role_rows(
            data, outer_step, role,
            rank=torch.distributed.get_rank() if torch.distributed.is_initialized() else 0,
        )
        probe_rows = int(data.meta_info.get("post_update_probe_rows", 0) or 0)
        kl_pg_metrics = {}
        if probe_rows > 0 and bool(getattr(self.actor.config, "use_kl_loss", False)):
            try:
                kl_pg_metrics = self._kl_pg_gradient_norms(data, probe_rows)
            except Exception as error:  # a diagnostic must never break training
                logger.warning(f"kl/pg gradient probe failed for role={role}: {error!r}")
                kl_pg_metrics = {"actor/kl_pg_probe_failed": 1.0}
        param_sample_before = self._sample_parameters() if probe_rows > 0 else None
        try:
            with maybe_pause_scheduler_step(
                getattr(self, "actor_lr_scheduler", None),
                advance=advance_lr_scheduler,
            ), scaled_role_lr(
                getattr(self, "actor_optimizer", None),
                float(data.meta_info.get("role_lr_scale", 1.0) or 1.0),
            ):
                output = super().update_actor(data)
        finally:
            if probe_alignment:
                self.actor._optimizer_step = original_optimizer_step
            log_gpu_memory_usage(
                f"After update_actor (role={role}, rows={len(data)})",
                logger=logger, level=logging.INFO, rank=None,
            )
            self.actor.config.ppo_mini_batch_size = configured
        if probe_rows > 0:
            try:
                output.meta_info["metrics"].update(
                    self._post_update_distance(data, probe_rows, param_sample_before)
                )
            except Exception as error:  # a diagnostic must never break training
                logger.warning(f"post-update distance probe failed for role={role}: {error!r}")
                output.meta_info["metrics"]["actor/post_update_probe_failed"] = 1.0
        output.meta_info["metrics"].update(kl_pg_metrics)
        grad_norms = output.meta_info["metrics"].get("actor/grad_norm")
        output.meta_info["metrics"]["actor/optimizer_step_attempts"] = (
            count_optimizer_step_attempts(grad_norms)
        )
        output.meta_info["metrics"]["actor/optimizer_steps_applied"] = (
            count_applied_optimizer_steps(
                grad_norms if grad_norms is not None else [],
                getattr(self.actor.config, "grad_norm_skip_threshold", None),
            )
        )
        output.meta_info["metrics"]["actor/update_rows_local"] = len(data)
        output.meta_info["metrics"]["actor/full_role_batch_update"] = float(
            full_role_batch
        )
        output.meta_info["metrics"]["actor/lr_scheduler_advanced"] = float(
            advance_lr_scheduler
        )
        if probe_alignment and captured_fingerprints:
            fingerprint = torch.stack(captured_fingerprints).mean(0)
            if getattr(self, "_memsp_gradient_step", None) != outer_step:
                self._memsp_gradient_step = outer_step
                self._memsp_gradient_fingerprints = {}
            previous = getattr(self, "_memsp_gradient_fingerprints", {})
            # ``super().update_actor`` may offload FSDP parameters back to CPU
            # before returning.  NCCL cannot reduce a CPU tensor, so keep the
            # tiny cosine accumulator on the active CUDA device independently
            # of the actor's post-update residency.
            device = (
                torch.device(get_device_name(), torch.cuda.current_device())
                if torch.cuda.is_available()
                else next(self.actor.actor_module.parameters()).device
            )
            for previous_role, previous_fingerprint in previous.items():
                parts = fingerprint_cosine_parts(fingerprint, previous_fingerprint)
                reduced = torch.tensor(parts, dtype=torch.float64, device=device)
                if torch.distributed.is_initialized():
                    torch.distributed.all_reduce(reduced, op=torch.distributed.ReduceOp.SUM)
                dot, current_sq, previous_sq = reduced.tolist()
                denominator = math.sqrt(max(0.0, current_sq * previous_sq))
                cosine = dot / denominator if denominator else 0.0
                output.meta_info["metrics"][
                    f"actor/gradient_cosine_with_{previous_role}"
                ] = cosine
            previous[role] = fingerprint
            self._memsp_gradient_fingerprints = previous
        return output

    def _sample_parameters(self, n_params: int = 8, n_coords: int = 1024):
        """Fixed coordinates of a few local parameter shards (relative-update probe)."""
        samples = []
        for parameter in self.actor.actor_module.parameters():
            flat = parameter.detach().view(-1)
            if flat.numel() < n_coords:
                continue
            generator = torch.Generator(device="cpu").manual_seed(len(samples))
            index = torch.randint(0, flat.numel(), (n_coords,), generator=generator).to(flat.device)
            samples.append((parameter, index, flat[index].float().clone()))
            if len(samples) >= n_params:
                break
        return samples

    def _kl_pg_gradient_norms(self, data, probe_rows: int) -> dict:
        """Gradient norm of the policy-gradient term vs the KL term, before this role's update (2026-10-31, ledger 347).

        The optimizer review: a raw kl_loss of .003-.004 x coef says nothing about whether the KL term controls the
        update; the ratio of the two gradient norms does. On up to ``probe_rows`` of the role's rows (the SP group's
        rows gathered as in compute_log_prob), one backward of the role's policy loss (its loss mode and aggregation,
        at ratio 1: the update's own starting point) and one of kl_loss_coef x the KL loss, each measured with the
        actor's own total-norm call (max_norm inf: nothing is clipped), gradients zeroed before and after.
        """
        from contextlib import nullcontext

        from verl import DataProto
        from verl.trainer.ppo.core_algos import agg_loss, get_policy_loss_fn, kl_penalty, parse_loss_agg_mode_roles
        from verl.utils.device import get_device_id
        from verl.workers.actor import dp_actor as dp

        actor = self.actor
        keys = ["responses", "input_ids", "attention_mask", "position_ids", "old_log_probs", "advantages",
                "response_mask", "ref_log_prob"]
        if getattr(self, "_is_offload_param", False) or any(key not in data.batch.keys() for key in keys):
            return {}
        # one micro-batch with gradients: keep it within the update's own per-GPU token budget (after the SP gather
        # each GPU holds sp x the rows at 1/sp of their length, the same token count as before it)
        budget = int(getattr(actor.config, "ppo_max_token_len_per_gpu", 16384) or 16384)
        lengths = data.batch["attention_mask"].sum(-1).tolist()
        n = total = 0
        for length in lengths[: int(probe_rows)]:
            if total + int(length) > budget:
                break
            total += int(length)
            n += 1
        # every rank must run the same collectives: all take the smallest row count of any rank
        if torch.distributed.is_initialized():
            count = torch.tensor([n], device=get_device_id())
            torch.distributed.all_reduce(count, op=torch.distributed.ReduceOp.MIN)
            n = int(count.item())
        if n <= 0:
            return {"actor/probe_grad_rows": 0.0}
        sample = DataProto.from_dict(tensors={key: data.batch[key][:n] for key in keys}).to(get_device_id())
        role = data.meta_info.get("memsp_role")
        scoped = str(actor.config.policy_loss.get("loss_mode_roles", "") or "").strip()
        loss_mode = actor.config.policy_loss.get("loss_mode", "vanilla")
        if scoped and role not in {r.strip() for r in scoped.split(",") if r.strip()}:
            loss_mode = "vanilla"
        agg = parse_loss_agg_mode_roles(str(actor.config.policy_loss.get("loss_agg_mode_roles", "") or "")).get(
            role, actor.config.loss_agg_mode)
        temperature = data.meta_info.get("temperature", 1.0)

        def total_norm() -> float:
            if isinstance(actor.actor_module, dp.FSDP):
                norm = actor.actor_module.clip_grad_norm_(max_norm=float("inf"))
            elif isinstance(actor.actor_module, dp.FSDPModule):
                norm = dp.fsdp2_clip_grad_norm_(actor.actor_module.parameters(), max_norm=float("inf"))
            else:
                norm = torch.nn.utils.clip_grad_norm_(actor.actor_module.parameters(), max_norm=float("inf"))
            return float(norm)

        manager = getattr(self, "ulysses_sharding_manager", None)
        norms = {}
        with (manager if manager is not None else nullcontext()):
            if manager is not None:
                sample = manager.preprocess_data(sample)
            batch = dict(sample.batch)
            mask = batch["response_mask"]
            actor.actor_module.train()
            for part in ("pg", "kl"):
                actor.actor_optimizer.zero_grad()
                _, log_prob = actor._forward_micro_batch(batch, temperature=temperature, calculate_entropy=False)
                if part == "pg":
                    loss = get_policy_loss_fn(loss_mode)(
                        old_log_prob=batch["old_log_probs"], log_prob=log_prob, advantages=batch["advantages"],
                        response_mask=mask, loss_agg_mode=agg, config=actor.config,
                    )[0]
                else:
                    kld = kl_penalty(logprob=log_prob, ref_logprob=batch["ref_log_prob"],
                                     kl_penalty=actor.config.kl_loss_type)
                    loss = agg_loss(loss_mat=kld, loss_mask=mask, loss_agg_mode=agg) * float(actor.config.kl_loss_coef)
                loss.backward()
                norms[part] = total_norm()
            actor.actor_optimizer.zero_grad()
        return {
            "actor/probe_grad_rows": float(n),
            "actor/probe_grad_norm_pg": norms["pg"],
            "actor/probe_grad_norm_kl": norms["kl"],
            "actor/probe_grad_norm_kl_over_pg": norms["kl"] / max(norms["pg"], 1e-12),
        }

    def _post_update_distance(self, data, probe_rows: int, param_sample_before) -> dict:
        """Behavior-policy distance after this role's update (2026-10-11).

        Recomputes log-probs on up to ``probe_rows`` of the role's own (already
        shuffled) rows with the updated weights and compares them with the stored
        rollout log-probs: the movement a role's trajectories actually experienced,
        including drift inherited from roles that updated before it. The logged
        ppo_kl cannot show this for a single-step role (its only micro-batch is
        computed before the step) and actor/kl_loss compares with the reference.
        """
        if getattr(self, "_is_offload_param", False):
            return {}
        from contextlib import nullcontext

        from verl import DataProto
        from verl.utils.device import get_device_id

        n = min(int(probe_rows), len(data))
        if n <= 0:
            return {}
        keys = ["responses", "input_ids", "attention_mask", "position_ids", "old_log_probs", "response_mask"]
        sample = DataProto.from_dict(
            tensors={key: data.batch[key][:n] for key in keys},
            meta_info={
                "micro_batch_size": self.config.rollout.log_prob_micro_batch_size_per_gpu,
                "max_token_len": self.config.rollout.log_prob_max_token_len_per_gpu,
                "use_dynamic_bsz": self.config.rollout.log_prob_use_dynamic_bsz,
                "temperature": data.meta_info.get("temperature", 1.0),
            },
        ).to(get_device_id())
        # 2026-10-31 (ledger 345): the probe used to return {} under Ulysses SP > 1, i.e. in every SP=2 run since
        # 10-23 (no actor/post_update_* metric was ever logged, so the post-update solver KL the optimizer review asks
        # for did not exist). As verl's own compute_log_prob does, the SP group's rows are gathered before the
        # sequence-parallel forward; every SP rank then holds the same gathered rows, which only scales the summed
        # numerators and denominators below by the SP size (every metric is a ratio of those sums).
        manager = getattr(self, "ulysses_sharding_manager", None)
        with (manager if manager is not None else nullcontext()):
            if manager is not None:
                sample = manager.preprocess_data(sample)
            with torch.no_grad():
                new_log_probs, _ = self.actor.compute_log_prob(data=sample, calculate_entropy=False)
        policy_loss = getattr(self.actor.config, "policy_loss", None)
        seq_low = seq_high = None
        if policy_loss is not None and hasattr(policy_loss, "get"):
            seq_low = policy_loss.get("gspo_clip_ratio_low", None)
            seq_high = policy_loss.get("gspo_clip_ratio_high", None)
        parts = policy_distance_metrics(
            sample.batch["old_log_probs"].to(new_log_probs.device), new_log_probs,
            sample.batch["response_mask"].to(new_log_probs.device),
            token_clip=(float(self.actor.config.clip_ratio_low), float(self.actor.config.clip_ratio_high)),
            seq_clip=(float(seq_low or 3e-4), float(seq_high or 4e-4)),
        )
        device = new_log_probs.device
        sums = [parts["tokens"], parts["k1_sum"], parts["k3_sum"], parts["token_clip_sum"],
                parts["seq_clip_sum"], parts["seqs"], 0.0, 0.0, parts["far_token_sum"]]
        for parameter, index, before in param_sample_before or []:
            after = parameter.detach().view(-1)[index].float()
            sums[6] += float(((after - before) ** 2).sum())
            sums[7] += float((before ** 2).sum())
        reduced = torch.tensor(sums, dtype=torch.float64, device=device)
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(reduced, op=torch.distributed.ReduceOp.SUM)
        tokens, k1, k3, token_clip, seq_clip, seqs, delta_sq, param_sq, far = reduced.tolist()
        lr_max = torch.tensor([parts["token_abs_log_ratio_max"]], dtype=torch.float64, device=device)
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(lr_max, op=torch.distributed.ReduceOp.MAX)
        abs_lr = sorted(parts["seq_abs_log_ratio"])
        out = {
            "actor/post_update_kl_k1": k1 / max(tokens, 1.0),
            "actor/post_update_kl_k3": k3 / max(tokens, 1.0),
            "actor/post_update_token_clipfrac": token_clip / max(tokens, 1.0),
            "actor/post_update_seq_clipfrac": seq_clip / max(seqs, 1.0),
            "actor/post_update_rows": seqs,
            "actor/post_update_token_abs_log_ratio_max": float(lr_max.item()),
            "actor/post_update_far_token_frac": far / max(tokens, 1.0),
        }
        if abs_lr:
            out["actor/post_update_seq_abs_log_ratio_p50"] = abs_lr[len(abs_lr) // 2]
            out["actor/post_update_seq_abs_log_ratio_p90"] = abs_lr[min(len(abs_lr) - 1, int(0.9 * len(abs_lr)))]
        if param_sq > 0:
            out["actor/post_update_param_rel_change"] = math.sqrt(delta_sq / param_sq)
        return out

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def save_checkpoint(self, local_path, hdfs_path=None, global_step=0, max_ckpt_to_keep=None):
        """HF saves stream the export unit by unit (2026-10-15; with resume contents since 2026-10-28).

        With ``hf_model`` in ``save_contents`` (the recipe's eval-only checkpoints, or the
        full-resume saves ``[model, optimizer, extra, hf_model]``)
        verl's path gathers the whole fp32 state dict into rank 0's host RAM
        (~33 GB for Qwen3-8B) and builds a bf16 model next to it (~16 GB): up to
        ~49 GB on top of a training job that already peaks at 200-240 GB of its
        256 GB cap. Here verl's checkpoint manager still does everything except
        the weights (rotation of old steps, config + tokenizer + generation
        config, fsdp_config.json, bookkeeping), and
        :mod:`quarl.worker.streaming_hf_export` writes the weights one FSDP unit
        at a time in ``CHECKPOINT_HF_DTYPE`` (bf16 in the recipe; unset keeps the
        fp32 masters), holding at most one ~5 GB shard on rank 0's host. The
        model/optimizer/extra shards are saved by verl first, so their host copies
        are freed before the export starts. Saves without ``hf_model``, LoRA and
        non-FSDP actors keep verl's path; ``QUARL_STREAMING_HF_EXPORT=0`` forces it.
        """
        from quarl.worker import streaming_hf_export as hf_export

        manager = getattr(self, "checkpoint_manager", None)
        contents = [str(item) for item in (getattr(manager, "checkpoint_save_contents", None) or [])]
        reason = hf_export.streaming_export_skip_reason(
            contents, getattr(self, "actor_module_fsdp", None), is_lora=bool(getattr(self, "_is_lora", False))
        )
        if reason is None and not getattr(self, "_is_actor", False):
            reason = "not an actor worker"
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        if reason is not None:
            if "hf_model" in contents and rank == 0:
                print(f"[QuarkActorRolloutRefWorker] verl hf_model checkpoint path: {reason}")
            return super().save_checkpoint(
                local_path, hdfs_path=hdfs_path, global_step=global_step, max_ckpt_to_keep=max_ckpt_to_keep
            )
        try:
            dtype = hf_export.resolve_export_dtype(os.environ.get(hf_export.ENV_DTYPE))
        except ValueError as error:  # the trainer's cast reports the same bad value; export fp32 masters
            if rank == 0:
                print(f"[QuarkActorRolloutRefWorker] {error}; exporting the master dtype")
            dtype = None
        from verl.utils.fsdp_utils import load_fsdp_model_to_gpu, offload_fsdp_model_to_cpu

        offload = bool(getattr(self, "_is_offload_param", False))
        if offload:
            load_fsdp_model_to_gpu(self.actor_module_fsdp)
        try:
            saved_contents = manager.checkpoint_save_contents
            manager.checkpoint_save_contents = [item for item in contents if item != "hf_model"]
            try:
                manager.save_checkpoint(
                    local_path=local_path, hdfs_path=hdfs_path, global_step=global_step,
                    max_ckpt_to_keep=max_ckpt_to_keep,
                )
            finally:
                manager.checkpoint_save_contents = saved_contents
            hf_export.export_fsdp_model_streaming(
                self.actor_module_fsdp,
                os.path.join(local_path, "huggingface"),
                dtype=dtype,
                max_shard_bytes=hf_export.max_shard_bytes_from_env(),
                rank=rank,
            )
            if torch.distributed.is_initialized():
                torch.distributed.barrier()  # rank 0 has renamed the shards into place
        finally:
            if offload:
                offload_fsdp_model_to_cpu(self.actor_module_fsdp)

    def _switch_tokenizer_chat_template(self):
        from quarl.utils.chat_template import QuarkChatTemplate

        print(
            "[QuarkActorRolloutRefWorker]: QuarkChatTemplate._current_template =", QuarkChatTemplate._current_template
        )

        self.tokenizer = switch_apply_chat_template(
            self.tokenizer, apply_chat_template_fn=QuarkChatTemplate.apply_chat_template
        )

    def _build_rollout(self, trust_remote_code=False):
        from torch.distributed.device_mesh import init_device_mesh

        # TODO(sgm): support FSDP hybrid shard for larger model
        infer_tp = self.config.rollout.tensor_model_parallel_size
        dp = self.world_size // infer_tp
        assert (
            self.world_size % infer_tp == 0
        ), f"rollout world_size: {self.world_size} is not divisible by infer_tp: {infer_tp}"
        rollout_device_mesh = init_device_mesh(
            get_device_name(), mesh_shape=(dp, infer_tp), mesh_dim_names=["dp", "infer_tp"]
        )

        rollout_name = self.config.rollout.name

        if rollout_name in ["sglang", "sglang_async"]:
            if rollout_name == "sglang_async":
                warnings.warn(
                    "'sglang_async' has been deprecated and merged into 'sglang'. "
                    "Please use 'sglang' going forward.",
                    DeprecationWarning,
                    stacklevel=2,
                )

            # NOTE(linjunrong): Due to recent fp8 support in SGLang. Now importing any symbol relate to
            # SGLang's model_runner would check CUDA device capability. However, due to verl's setting,
            # the main process of ray can not find any CUDA device, which would potentially lead to:
            # "RuntimeError: No CUDA GPUs are available".
            # For this reason, sharding_manager.__init__ should not import FSDPSGLangShardingManager and
            # we import it here use the abs path.
            # check: https://github.com/sgl-project/sglang/blob/00f42707eaddfc2c0528e5b1e0094025c640b7a0/python/sglang/srt/layers/quantization/fp8_utils.py#L76
            from verl.workers.sharding_manager.fsdp_sglang import (
                FSDPSGLangShardingManager,
            )

            class QuarkFSDPSGLangShardingManager(FSDPSGLangShardingManager):
                """Bridge veRL a970718's sync API to current event policies."""

                def __enter__(self):
                    ensure_current_event_loop()
                    return super().__enter__()

                def __exit__(self, exc_type, exc_value, traceback):
                    ensure_current_event_loop()
                    return super().__exit__(exc_type, exc_value, traceback)

            from quarl.worker.rollout.sglang_rollout import QuarkSGLangRollout

            rollout_cls = QuarkSGLangRollout
            logger.info("Using QuarkSGLangRollout with standard rollout")

            local_path = copy_to_local(self.config.model.path)
            log_gpu_memory_usage(f"Before building {rollout_name} rollout", logger=logger)

            self._switch_tokenizer_chat_template()

            rollout = rollout_cls(
                actor_module=local_path,
                config=self.config.rollout,
                processing_class=self.processor if self.processor is not None else self.tokenizer,
                model_hf_config=self.actor_model_config,
                trust_remote_code=trust_remote_code,
            )
            log_gpu_memory_usage(f"After building {rollout_name} rollout", logger=logger)

            if torch.distributed.get_world_size() == 1:
                self.config.rollout.load_format = "dummy_hf"

            rollout_sharding_manager = QuarkFSDPSGLangShardingManager(
                module=self.actor_module_fsdp,
                inference_engine=rollout._engine,
                model_config=self.actor_model_config,
                rollout_config=self.config.rollout,
                full_params="hf" in self.config.rollout.load_format,
                device_mesh=rollout_device_mesh,
                offload_param=self._is_offload_param,
                multi_stage_wake_up=self.config.rollout.multi_stage_wake_up,
            )
            log_gpu_memory_usage("After building sharding manager", logger=logger)

        else:
            raise NotImplementedError(f"Rollout name: {self.config.rollout.name} is not supported")

        return rollout, rollout_sharding_manager
