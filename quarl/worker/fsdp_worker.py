import logging
import math
import os
import warnings
from contextlib import contextmanager
from functools import partial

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
    make_nd_compute_dataproto_dispatch_fn,
    register,
)

from quarl.utils.patch.chat_template import switch_apply_chat_template

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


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
    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="actor"))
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
        selected = role_update_minibatch_size(
            len(data),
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
        try:
            with maybe_pause_scheduler_step(
                getattr(self, "actor_lr_scheduler", None),
                advance=advance_lr_scheduler,
            ):
                output = super().update_actor(data)
        finally:
            if probe_alignment:
                self.actor._optimizer_step = original_optimizer_step
            self.actor.config.ppo_mini_batch_size = configured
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

        # verl >= cb809d6 dispatches generate_sequences via a named "rollout" mesh;
        # workers that skip this registration fail _query_dispatch_info at first use
        is_collect = rollout_device_mesh["infer_tp"].get_local_rank() == 0
        self._register_dispatch_collect_info(
            "rollout", dp_rank=rollout_device_mesh["dp"].get_local_rank(), is_collect=is_collect
        )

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
            from verl.workers.sharding_manager.fsdp_sglang import FSDPSGLangShardingManager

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

            rollout_sharding_manager = FSDPSGLangShardingManager(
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
