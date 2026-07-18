# Quark RL Team

__all__ = ["SSPRayPPOTrainer", "SSPDataManager", "ProblemExtractor"]


def __getattr__(name):
    """Keep lightweight utilities importable without initializing Ray/verl."""
    if name == "SSPDataManager":
        from quarl.utils.ssp_data_manager import SSPDataManager
        return SSPDataManager
    if name == "SSPRayPPOTrainer":
        from quarl.trainer.ppo.ssp_ray_trainer import SSPRayPPOTrainer
        return SSPRayPPOTrainer
    if name == "ProblemExtractor":
        from quarl.utils.problem_extraction import ProblemExtractor
        return ProblemExtractor
    raise AttributeError(name)
