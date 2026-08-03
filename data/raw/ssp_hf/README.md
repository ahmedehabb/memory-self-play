---
license: apache-2.0
task_categories:
- text-generation
language:
- en
tags:
- reinforcement-learning
- self-play
- agents
---

# Search Self-Play (SSP) Dataset

[**Paper**](https://huggingface.co/papers/2510.18821) | [**arXiv**](https://arxiv.org/abs/2510.18821) | [**Code**](https://github.com/Qwen-Applications/SSP)

**Search Self-Play (SSP)** is a reinforcement learning framework designed for training adversarial self-play agents with integrated search capabilities—enabling both proposer and solver agents to conduct multi-turn search engine calling and reasoning in a coordinated manner.

Through RL training with rule-based outcome rewards, SSP enables two roles to co-evolve in an adversarial competition: the proposer learns to generate increasingly challenging problems that require search and reasoning, while the solver develops stronger search and reasoning capabilities to tackle these problems.

This repository contains the ground-truth list used in training and the QA pairs used for evaluation as described in the paper "Search Self-play: Pushing the Frontier of Agent Capability without Supervision".

## Data Preparation

Unlike supervised learning approaches, SSP does not require question-answer pairs. Instead, it only needs proposer prompts that guide the problem generation. 

After downloading the training data, you can use the preprocessing script provided in the [official repository](https://github.com/Qwen-Applications/SSP) to format the data into the required structure for training:

```bash
python examples/data_preprocess/preprocess_ssp_train_dataset.py --input /path/to/jsonl --output /path/to/processed_jsonl
```

Note that evaluation data is already in the required format and does not need to be preprocessed.

## Citation

If you find this work or dataset useful, please cite:

```bibtex
@article{lu2025searchselfplay,
  title={Search Self-play: Pushing the Frontier of Agent Capability without Supervision},
  author={Lu, Hongliang and Wen, Yuhang and Cheng, Pengyu and Ding, Ruijin and Xu, Haotian and Guo, Jiaqi and Wang, Chutian and Chen, Haonan and Jiang, Xiaoxi and Jiang, Guanjun},
  journal={arXiv preprint arXiv:2510.18821},
  year={2025}
}
```