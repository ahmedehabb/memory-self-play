import logging
import os
from functools import partial
from pprint import pprint

import hydra
import ray
from verl.trainer.ppo.reward import get_custom_reward_fn
from verl.utils import hf_processor, hf_tokenizer
from verl.utils.fs import copy_to_local


def setup_logging():
    log_level_str = os.getenv("LOG_LEVEL", "WARNING").upper()
    log_level = getattr(logging, log_level_str, logging.WARNING)

    logging.getLogger().setLevel(log_level)

    logging.getLogger("quarl").setLevel(log_level)
    logging.getLogger("verl").setLevel(log_level)

    for logger_name in [
        "verl.workers.rollout.sglang_rollout",
    ]:
        logger = logging.getLogger(logger_name)
        logger.setLevel(log_level)
        logger.propagate = True

    print(f"Logging level set to: {log_level_str} ({log_level})")

setup_logging()


@hydra.main(config_path="config", config_name="rl_config", version_base=None)
def main(config):
    run_ppo(config)


RAY_OBJECT_STORE_JOB_FRACTION = 0.2


def ray_object_store_bytes(env=None):
    """Plasma store size for ray.init, or None for Ray's default.

    Ray sizes its store from the node's RAM (capped at 200 GB), not from the
    Slurm job's memory limit. On a 2 TB node inside a 256 GB job the store's
    touched /dev/shm pages grew to ~100 GB by step 19, and the step-20 FSDP
    checkpoint save then crossed the job limit and was OOM-killed
    (ms3 c1, 2026-10-05). Explicit RAY_OBJECT_STORE_MEMORY_BYTES wins;
    otherwise use a fraction of SLURM_MEM_PER_NODE (MB). Ray spills to disk
    when the store is full, so a smaller store is slower, never wrong.
    """
    env = os.environ if env is None else env
    explicit = env.get("RAY_OBJECT_STORE_MEMORY_BYTES")
    if explicit:
        value = int(explicit)
        if value <= 0:
            raise ValueError(f"RAY_OBJECT_STORE_MEMORY_BYTES must be positive; got {explicit!r}")
        return value
    job_mem_mb = env.get("SLURM_MEM_PER_NODE")
    if job_mem_mb and job_mem_mb.isdigit() and int(job_mem_mb) > 0:
        return int(int(job_mem_mb) * 1024 * 1024 * RAY_OBJECT_STORE_JOB_FRACTION)
    return None


def run_ppo(config) -> None:
    if not ray.is_initialized():
        # this is for local ray cluster
        object_store_memory = ray_object_store_bytes()
        print(f"Ray object store memory: {object_store_memory if object_store_memory else 'ray default'}")
        ray.init(
            runtime_env={
                "env_vars": {"TOKENIZERS_PARALLELISM": "true", "NCCL_DEBUG": "WARN", "VLLM_LOGGING_LEVEL": "WARN"}
            },
            num_cpus=config.ray_init.num_cpus,
            object_store_memory=object_store_memory,
        )

    runner = TaskRunner.remote()
    ray.get(runner.run.remote(config))


@ray.remote(num_cpus=1)  # please make sure main_task is not scheduled on head
class TaskRunner:
    def run(self, config):
        # print initial config

        from omegaconf import OmegaConf

        pprint(OmegaConf.to_container(config, resolve=True))  # resolve=True will eval symbol values
        OmegaConf.resolve(config)

        # download the checkpoint from hdfs
        local_path = copy_to_local(config.actor_rollout_ref.model.path)

        # instantiate tokenizer

        trust_remote_code = config.data.get("trust_remote_code", False)
        tokenizer = hf_tokenizer(local_path, trust_remote_code=trust_remote_code)
        # used for multimodal LLM, could be none
        processor = hf_processor(local_path, use_fast=True)

        if config.quark.task_type == "quark_deep_search":
            from quarl.utils.patch.metric_patch import apply_metric_patch

            apply_metric_patch(tokenizer)

        # cls should be imported after apply_metric_patch
        # from verl.trainer.ppo.ray_trainer import RayPPOTrainer

        # Check if self-play is enabled
        use_self_play = config.get("self_play", {}).get("enable", False)
        use_memsp = config.get("memsp", {}).get("enable", False)
        if use_memsp:
            from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer as TrainerClass

            print("Using MemSP (memory self-play) Trainer")
        elif use_self_play:
            from quarl.trainer.ppo.ssp_ray_trainer import SSPRayPPOTrainer as TrainerClass

            print("Using Self-Play PPO Trainer")
        else:
            from verl.trainer.ppo.ray_trainer import RayPPOTrainer as TrainerClass

            print("Using Standard PPO Trainer")

        # define worker classes
        if config.actor_rollout_ref.actor.strategy in ["fsdp", "fsdp2"]:
            assert config.critic.strategy in ["fsdp", "fsdp2"]
            from verl.single_controller.ray import RayWorkerGroup
            from verl.workers.fsdp_workers import ActorRolloutRefWorker, AsyncActorRolloutRefWorker, CriticWorker

            if config.quark.task_type == "quark_deep_search":
                from quarl.worker.fsdp_worker import QuarkActorRolloutRefWorker

                actor_rollout_cls = QuarkActorRolloutRefWorker
            elif config.actor_rollout_ref.rollout.mode == "async":
                actor_rollout_cls = AsyncActorRolloutRefWorker
            else:
                actor_rollout_cls = ActorRolloutRefWorker

            ray_worker_group_cls = RayWorkerGroup

        elif config.actor_rollout_ref.actor.strategy == "megatron":
            assert config.actor_rollout_ref.actor.strategy == config.critic.strategy
            from verl.single_controller.ray.megatron import NVMegatronRayWorkerGroup
            from verl.workers.megatron_workers import ActorRolloutRefWorker, CriticWorker

            actor_rollout_cls = ActorRolloutRefWorker
            ray_worker_group_cls = NVMegatronRayWorkerGroup

        else:
            raise NotImplementedError

        from verl.trainer.ppo.ray_trainer import ResourcePoolManager, Role

        role_worker_mapping = {
            Role.ActorRollout: ray.remote(actor_rollout_cls),
            Role.Critic: ray.remote(CriticWorker),
        }

        global_pool_id = "global_pool"
        resource_pool_spec = {
            global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
        }
        mapping = {
            Role.ActorRollout: global_pool_id,
            Role.Critic: global_pool_id,
        }

        # we should adopt a multi-source reward function here
        # - for rule-based rm, we directly call a reward score
        # - for model-based rm, we call a model
        # - for code related prompt, we send to a sandbox if there are test cases
        # - finally, we combine all the rewards together
        # - The reward type depends on the tag of the data
        if config.reward_model.enable:
            if config.reward_model.strategy in ["fsdp", "fsdp2"]:
                from verl.workers.fsdp_workers import RewardModelWorker

            elif config.reward_model.strategy == "megatron":
                from verl.workers.megatron_workers import RewardModelWorker
            else:
                raise NotImplementedError
            role_worker_mapping[Role.RewardModel] = ray.remote(RewardModelWorker)
            mapping[Role.RewardModel] = global_pool_id

        # use reference model
        if config.algorithm.use_kl_in_reward or config.actor_rollout_ref.actor.use_kl_loss:
            role_worker_mapping[Role.RefPolicy] = ray.remote(ActorRolloutRefWorker)
            mapping[Role.RefPolicy] = global_pool_id

        reward_fn = load_reward_manager(
            config, tokenizer, num_examine=0, **config.reward_model.get("reward_kwargs", {})
        )
        if (
            config.quark.task_type == "quark_deep_search"
            and config.quark.diff_val_reward_fn_config.custom_reward_function.path
        ):
            # use a different reward function for validation
            val_reward_fn = load_reward_manager(config.quark.diff_val_reward_fn_config, tokenizer, num_examine=1)
        else:
            val_reward_fn = load_reward_manager(config, tokenizer, num_examine=1)
        resource_pool_manager = ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=mapping)

        from verl.utils.dataset.rl_dataset import collate_fn

        train_dataset = create_rl_dataset(config.data.train_files, config)
        val_dataset = create_rl_dataset(config.data.val_files, config)
        train_sampler = create_rl_sampler(config.data, train_dataset)
        trainer = TrainerClass(
            config=config,
            tokenizer=tokenizer,
            processor=processor,
            role_worker_mapping=role_worker_mapping,
            resource_pool_manager=resource_pool_manager,
            ray_worker_group_cls=ray_worker_group_cls,
            reward_fn=reward_fn,
            val_reward_fn=val_reward_fn,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            collate_fn=collate_fn,
            train_sampler=train_sampler,
        )
        trainer.init_workers()
        trainer.fit()


def create_rl_dataset(data_paths, config, tokenizer=None, processor=None):
    """Create a dataset.

    Arguments:
        config.data: The data config.
        tokenizer (Tokenizer): The tokenizer.
        processor (Processor): The processor.

    Returns:
        dataset (Dataset): The dataset.
    """
    from torch.utils.data import Dataset
    from verl.utils import hf_processor, hf_tokenizer
    from verl.utils.dataset.rl_dataset import RLHFDataset
    from verl.utils.fs import copy_to_local

    local_path = copy_to_local(config.actor_rollout_ref.model.path)
    trust_remote_code = config.data.get("trust_remote_code", False)

    if tokenizer is None:
        tokenizer = hf_tokenizer(local_path, trust_remote_code=trust_remote_code)
    if processor is None:
        processor = hf_processor(local_path, use_fast=True)

    if config.quark.task_type == "quark_deep_search":
        from quarl.utils.chat_template import QuarkChatTemplate as QSCT
        from quarl.utils.patch.chat_template import switch_apply_chat_template

        print("[create_rl_dataset]: QuarkChatTemplate._current_template =", QSCT._current_template)

        tokenizer = switch_apply_chat_template(tokenizer, QSCT.apply_chat_template)
        processor = switch_apply_chat_template(processor, QSCT.apply_chat_template)

    dataset_cls = RLHFDataset

    print(f"Using dataset class: {dataset_cls.__name__}")

    dataset = dataset_cls(
        data_files=data_paths,
        tokenizer=tokenizer,
        processor=processor,
        config=config.data,
    )

    return dataset


def load_reward_manager(config, tokenizer, num_examine, **reward_kwargs):
    reward_manager_name = config.reward_model.get("reward_manager", "naive")
    print(f"Loading reward manager: {reward_manager_name}")
    if reward_manager_name == "naive":
        from verl.workers.reward_manager import NaiveRewardManager

        reward_manager_cls = NaiveRewardManager
    elif reward_manager_name == "prime":
        from verl.workers.reward_manager import PrimeRewardManager

        reward_manager_cls = PrimeRewardManager
    elif reward_manager_name == "batch":
        from verl.workers.reward_manager import BatchRewardManager

        reward_manager_cls = BatchRewardManager
    elif reward_manager_name == "dapo":
        from verl.workers.reward_manager import DAPORewardManager

        reward_manager_cls = DAPORewardManager

    elif reward_manager_name == "quark":
        from quarl.reward import get_custom_reward_fns
        from quarl.reward.manager import QuarkRewardManager

        return QuarkRewardManager(
            tokenizer=tokenizer,
            num_examine=num_examine,
            reward_fns=get_custom_reward_fns(config),
            reward_fn_key=config.data.reward_fn_key,
            save_records=False,
            save_path=config.reward_model.get("save_path", None),
        )

    elif reward_manager_name == "naive_with_prompt":
        from quarl.reward.manager import NaiveRewardManagerComputeWithPrompt

        reward_manager_cls = NaiveRewardManagerComputeWithPrompt

    else:
        raise NotImplementedError

    compute_score = get_custom_reward_fn(config)

    if reward_manager_name == "naive_with_prompt":

        return reward_manager_cls(
            tokenizer=tokenizer,
            num_examine=num_examine,
            compute_score=compute_score,
            reward_fn_key=config.data.reward_fn_key,
            save_records=False,
            save_path=config.reward_model.get("save_path", None),
            **reward_kwargs,
        )
    else:
        return reward_manager_cls(
            tokenizer=tokenizer,
            num_examine=num_examine,
            compute_score=compute_score,
            reward_fn_key=config.data.reward_fn_key,
            **reward_kwargs,
        )


def create_rl_sampler(data_config, dataset):
    """Create a sampler for the dataset.

    Arguments:
        data_config: The data config.
        dataset (Dataset): The dataset.

    Returns:
        sampler (Sampler): The sampler.
    """
    import torch
    from torch.utils.data import RandomSampler, SequentialSampler

    # use sampler for better ckpt resume
    if data_config.shuffle:
        train_dataloader_generator = torch.Generator()
        train_dataloader_generator.manual_seed(data_config.get("seed", 1))
        sampler = RandomSampler(data_source=dataset, generator=train_dataloader_generator)
    else:
        sampler = SequentialSampler(data_source=dataset)

    return sampler


if __name__ == "__main__":
    main()
