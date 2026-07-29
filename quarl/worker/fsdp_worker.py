import logging
import math
import os
import warnings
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


def role_update_minibatch_size(
    local_batch_size: int,
    configured_minibatch_size: int,
    micro_batch_size: int,
    *,
    full_role_batch_update: bool,
) -> int:
    """Choose the local actor mini-batch size for one dispatched role batch.

    A full-role update accumulates every retained row before one optimizer
    step.  This preserves all post-filter data without implicitly giving roles
    with more rows more optimizer steps.
    """
    if not full_role_batch_update:
        return configured_minibatch_size
    if local_batch_size <= 0:
        raise ValueError("a full-role update requires a non-empty local batch")
    if micro_batch_size <= 0 or local_batch_size % micro_batch_size:
        raise ValueError(
            "full-role local batch must be divisible by the actor micro-batch size"
        )
    return local_batch_size


def count_applied_optimizer_steps(grad_norms, skip_threshold=None) -> int:
    """Mirror the actor's finite/threshold gates for dashboard accounting."""
    if not isinstance(grad_norms, (list, tuple)):
        grad_norms = [grad_norms]
    return sum(
        math.isfinite(float(value))
        and (skip_threshold is None or float(value) <= float(skip_threshold))
        for value in grad_norms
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
        )
        self.actor.config.ppo_mini_batch_size = selected
        try:
            output = super().update_actor(data)
        finally:
            self.actor.config.ppo_mini_batch_size = configured
        output.meta_info["metrics"]["actor/optimizer_step_attempts"] = (
            self.actor.config.ppo_epochs if full_role_batch else
            self.actor.config.ppo_epochs * max(1, -(-len(data) // configured))
        )
        output.meta_info["metrics"]["actor/optimizer_steps_applied"] = (
            count_applied_optimizer_steps(
                output.meta_info["metrics"].get("actor/grad_norm", []),
                getattr(self.actor.config, "grad_norm_skip_threshold", None),
            )
        )
        output.meta_info["metrics"]["actor/update_rows_local"] = len(data)
        output.meta_info["metrics"]["actor/full_role_batch_update"] = float(
            full_role_batch
        )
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
