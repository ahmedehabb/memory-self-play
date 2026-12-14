# Memory Self-Play (MemSP)

Memory Self-Play trains language-model agents to manage long-term conversational memory through reinforcement learning. A single model learns to write a compact memory, propose questions grounded in conversations, and answer from the stored memory. Training uses raw conversations and generates its own question–answer pairs and rewards. Held-out benchmark questions measure evaluation performance.

![Memory Self-Play overview from the paper. Three roles share one model and learn from raw conversations through question verification and role-specific rewards.](assets/img/memsp-overview.png)

## How it works

1. **Write.** As new sessions arrive, the memory writer adds, updates, or deletes entries under a token budget. During training, alternative writer rollouts produce different memory banks for the same conversation.
2. **Ask.** The proposer reads the conversation and generates a question, a reference answer, and supporting turns. The model checks candidates for answer correctness, grounding, consistency, uniqueness, duplication, and question-type requirements.
3. **Answer and learn.** The solver searches a memory bank and answers from retrieved entries. The proposer earns reward for questions the solver answers more reliably from some banks than others. The writer earns reward for edits that improve downstream answers, and the solver earns reward for correctness.

## Results

The main LoCoMo evaluation reports overall token-level F1 on a held-out split of six conversations and 973 questions. Each base row uses the corresponding pretrained model in the memory pipeline.

| Backbone | Base F1 | MemSP F1 | Gain |
| --- | ---: | ---: | ---: |
| Qwen3-4B | 29.98 | **53.15** | +23.17 |
| Qwen3-8B | 42.11 | **54.75** | +12.64 |
| Gemma-3-4B-IT | 5.11 | **30.37** | +25.26 |
| SmolLM3-3B | 8.42 | **25.46** | +17.04 |
| Llama-3.2-3B-Instruct | 7.99 | **11.49** | +3.50 |
| Llama-3.1-8B-Instruct | 29.01 | **39.51** | +10.50 |

The experiments also cover training on different conversation sources, generalization to MSC-QA, LongMemEval, and MemBench, transfer to Mem0 and A-Mem, memory budgets, ablations, and seed stability. With Qwen3-4B, replacing the between-branch proposer reward with an intermediate-difficulty reward lowers LoCoMo F1 from 53.15 to 48.41. Framework transfer varies by backbone, including a drop for Qwen3-4B on A-Mem. [Full experiment results](docs/PAPER_TABLES.md)

## Setup and entry points

The training runtime targets Linux x86-64 with NVIDIA GPUs and Conda. The setup script creates a Python 3.10 environment and installs the pinned veRL revision and CUDA dependencies. [Runtime setup script](scripts/setup_ssp_env.sh)

```bash
git clone https://github.com/ahmedehabb/memory-self-play.git
cd memory-self-play
bash scripts/setup_ssp_env.sh
```

| Task | Entry point |
| --- | --- |
| Build LoCoMo training data from raw sessions and the historical conversation corpus | [build_hist25_training_data.py](examples/memsp/build_hist25_training_data.py) |
| Configure multi-session self-play | [Multi-session recipe](examples/memsp/recipe_multisession.env) |
| Start the memory service | [start_memory_server.sh](examples/memsp/start_memory_server.sh) |
| Run training or evaluation with the trainer | [train_s4_scratch.sh](examples/memsp/train_s4_scratch.sh) |
| Evaluate Mem0 and A-Mem | [Framework evaluation scripts](eval_frameworks/) |

For a training run, set the actor checkpoint, training and validation Parquet paths, session corpus, and memory-service URL through `ACTOR_PATH`, `TRAIN_FILE`, `VAL_FILE`, `SESSIONS_PARQUET`, and `MEMORY_SERVER_URL`. The launcher sources the multi-session recipe and runs on a GPU compute node. [Training launcher](examples/memsp/train_s4_scratch.sh) · [Cluster launch guidance](AGENTS.md)

## Paper data

The exact LoCoMo-derived artifacts used by the paper runs are tracked in the
repository. See [data/README.md](data/README.md) for hashes, split IDs, counts,
and provenance.

| Role | Repository path |
| --- | --- |
| Historical 25-conversation training source | `data/raw/locomo_historical25_unlabeled.json` |
| Session bank read by the trainer | `data/streams/locomo_sessions_with_hist25.parquet` |
| Full training endpoint set | `data/streams/locomo_train_conv30_43_hist25.parquet` |
| Paper training endpoint set (`k >= 7`) | `data/streams/locomo_train_conv30_43_hist25_kge7.parquet` |
| Validation split (`conv-26`, `conv-49`) | `data/streams/stage4_small_writer_val.parquet` |
| Locked test split (`conv-41`, `conv-42`, `conv-44`, `conv-47`, `conv-48`, `conv-50`) | `data/streams/stage4_small_writer_test.parquet` |

The canonical recipe uses the `kge7` training file, not the full 493-row
intermediate. Validation and test annotations are loaded from LoCoMo at runtime;
the tracked Parquets define the exact conversation windows and split membership.

## License

[Apache License 2.0](LICENSE)

The LoCoMo-derived data package has separate terms; see
[data/README.md](data/README.md#license-and-attribution).

## Citation

Bibliographic details will be added once the paper title and citation metadata are finalized.

## Acknowledgements

This codebase builds on Search Self-Play (SSP), which builds on Search-R1 and veRL. We thank the original authors for releasing their implementations. [Search Self-Play](https://github.com/Qwen-Applications/SSP) · [Search-R1](https://github.com/PeterGriffinJin/Search-R1) · [veRL](https://github.com/volcengine/verl)
