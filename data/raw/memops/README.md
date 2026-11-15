# MemOps source

The open-memory dataset builder reads `repo/generated_result/4-inject_evidence_with_distractors`.
The downloaded upstream repository is excluded from Git. Restore the inspected version with:

```bash
git clone https://github.com/MemTensor/MemOps data/raw/memops/repo
git -C data/raw/memops/repo checkout 312af65e2c7b6d1b70f062ffa8b4cde32aaf6f35
```

Run these commands from the project root. Conversion and split rules are in
`examples/memsp/open_memory_datasets.py` and `quarl/memsp/split_contract.py`.
