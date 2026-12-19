# Memory Self-Play (MemSP)

Memory Self-Play trains language models to manage long-term conversational memory with reinforcement learning. The same model writes a compact memory, generates and verifies questions grounded in the dialogue, and answers from retrieved memory. It generates its training supervision from raw conversations. Benchmark question–answer pairs are used for validation and testing.

![Memory Self-Play overview from the paper. Three roles share one model and learn from raw conversations through question verification and role-specific rewards.](assets/img/memsp-overview.png)

## How it works

1. **Write.** As new sessions arrive, the memory writer adds, updates, or deletes entries under a token budget. During training, alternative writer rollouts produce different memory banks for the same conversation.
2. **Ask.** The proposer generates a question, a reference answer, and supporting turn IDs. Verification checks that the evidence supports the answer, that the answer is unique and consistent with the conversation, and that the question meets its type requirements. The pipeline also filters duplicates. Training generates single-hop, multi-hop, and temporal questions. The LoCoMo evaluation also includes open-domain questions.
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

### Generalization

- **New benchmarks.** After training on LoCoMo dialogue, Qwen3-8B improves on MSC-QA (50.42 → 57.36), LongMemEval (23.51 → 34.11), and MemBench (31.00 → 34.34). Qwen3-4B also improves on all three.
- **Training dialogue.** Qwen3-4B trained on MSC alone reaches 48.48 F1 on held-out LoCoMo, and LongMemEval alone reaches 49.43, compared with 29.98 for the base model. The experiments also cover LoCoMo + MSC and LoCoMo + LongMemEval. The best source or mixture depends on the evaluation benchmark.
- **Memory frameworks.** With Qwen3-8B, MemSP improves Mem0 (18.18 → 22.42 F1) and A-Mem (37.53 → 40.63 F1). With Qwen3-4B, Mem0 changes by +0.22 points and A-Mem drops from 44.73 to 32.62.

### Memory budgets

For Qwen3-8B, the lower-budget runs continue training from the 0.40-budget checkpoint. Each row evaluates all models at the listed budget on the same LoCoMo test split.

| Budget fraction | Base F1 | 0.40-trained MemSP F1 | MemSP adapted to target budget F1 |
| --- | ---: | ---: | ---: |
| 0.18 | 39.94 | 43.43 | **49.31** |
| 0.25 | 41.57 | 46.18 | **53.01** |
| 0.40 | 42.11 | **54.75** | — |

### Ablations and seed stability

Replacing the between-branch proposer reward with intermediate difficulty drops Qwen3-4B from 53.15 to 48.41 F1. The ablations also cover role updates, writer citations, and the size cost. Qwen3-4B averages **51.62 ± 1.41** F1 across three training seeds. Repeated evaluation of fixed checkpoints gives **53.52 ± 0.75** for Qwen3-4B and **53.93 ± 0.99** for Qwen3-8B (mean ± SD). [Full results by question type, benchmark, and checkpoint](docs/PAPER_TABLES.md)

## Failure analysis

The paper examines memory evidence lost during training, reward designs that give weak or misleading feedback, invalid questions that escape verification, and coupled writer–solver collapse. In one replay on 308 LoCoMo validation questions, changing only the solver improved F1 from 41.15 to 43.00, while changing only the memory bank lowered it to 30.36. The replay isolates the bank regression for those saved checkpoints. [Failure-analysis notes](docs/memsp_failure_modes_story.html)

![Frozen-bank replay from the paper. Replacing the step-5 solver adds 1.85 F1, while replacing its memory bank costs 10.79 F1. Both banks were built at budget 0.25.](assets/img/memsp-bank-swap.png)

## Setup and entry points

The training runtime targets Linux x86-64 with NVIDIA GPUs and Conda. The setup script creates a Python 3.10 environment and installs the pinned veRL revision and CUDA dependencies. [Runtime setup script](scripts/setup_ssp_env.sh)

```bash
git clone https://github.com/ahmedehabb/memory-self-play.git
cd memory-self-play
bash scripts/setup_ssp_env.sh
bash scripts/setup_memsp_data.sh
```

| Task | Entry point |
| --- | --- |
| Build LoCoMo training data from raw sessions and the historical conversation corpus | [build_hist25_training_data.py](examples/memsp/build_hist25_training_data.py) |
| Configure multi-session self-play | [Multi-session recipe](examples/memsp/recipe_multisession.env) |
| Start the memory service | [start_memory_server.sh](examples/memsp/start_memory_server.sh) |
| Run training or evaluation with the trainer | [train_s4_scratch.sh](examples/memsp/train_s4_scratch.sh) |
| Evaluate Mem0 and A-Mem | [Framework evaluation scripts](eval_frameworks/) |
| Score answers with LLM-as-a-Judge (Memory-R2 protocol, gpt-4o-mini) | [Judge prompt](docs/LLM_JUDGE_PROMPT.md) · [llm_judge_locomo.py](eval_frameworks/llm_judge_locomo.py) |
| Find training and evaluation settings for the paper | [Curated launchers](scripts/launchers/README.md) |
| Rebuild the MSC-QA and MemBench evaluation inputs from the benchmark sources | [Evaluation data builder](scripts/build_ood_eval_msc_membench.py) |
| Read the prompt implementation | [Writer](quarl/memsp/stage2_prompts.py), [proposer](quarl/memsp/search_proposer.py), [correctness verifier](quarl/memsp/correctness_judge.py), [uniqueness verifier](quarl/memsp/uniqueness_gate.py), [consistency adjudicator](quarl/memsp/gate_adjudicator.py), [list verifiers](quarl/memsp/list_item_gate.py), [solver](quarl/trainer/ppo/memsp_ray_trainer.py), [answer grader](quarl/memsp/self_judge.py), [evaluation judge](docs/LLM_JUDGE_PROMPT.md) |

For a training run, set the actor checkpoint, training and validation Parquet paths, session corpus, and memory-service URL through `ACTOR_PATH`, `TRAIN_FILE`, `VAL_FILE`, `SESSIONS_PARQUET`, and `MEMORY_SERVER_URL`. The launcher sources the multi-session recipe and runs on a GPU compute node. [Training launcher](examples/memsp/train_s4_scratch.sh) · [Cluster launch guidance](AGENTS.md)

The archived launchers record the original cluster paths and flags. Exact reruns also require the original checkpoints, staged source and resolved configurations referenced by those scripts. These are external to this checkout, as are the generated out-of-domain datasets and raw run traces. The manuscript includes abridged prompt templates. The links above point to the checked-in prompt code.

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

The training pool starts with dialogue from two released LoCoMo conversations and 25 additional conversations produced with the same generation pipeline. The full intermediate has 493 endpoints across 27 conversations. The canonical `kge7` paper input retains 304 endpoints across 26 conversations. Training uses dialogue without QA annotations. The tracked validation and test Parquets define the conversation windows and split membership, and the setup script fetches the checksum-pinned LoCoMo annotations for scoring.

## License

[Apache License 2.0](LICENSE)

The LoCoMo-derived data package has separate terms; see
[data/README.md](data/README.md#license-and-attribution).

## Citation

Bibliographic details will be added once the paper title and citation metadata are finalized.

## Acknowledgements

This codebase builds on Search Self-Play (SSP), which builds on Search-R1 and veRL. We thank the original authors for releasing their implementations. [Search Self-Play](https://github.com/Qwen-Applications/SSP) · [Search-R1](https://github.com/PeterGriffinJin/Search-R1) · [veRL](https://github.com/volcengine/verl)
