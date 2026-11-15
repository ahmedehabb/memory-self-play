# REALTALK source

The open-memory dataset builder reads `repo/data`.
The downloaded upstream repository is excluded from Git. Restore the inspected version with:

```bash
git clone https://github.com/danny911kr/REALTALK data/raw/realtalk/repo
git -C data/raw/realtalk/repo checkout 48b3ab884a34baf659243d3188df478dd401a70a
```

Run these commands from the project root. Conversion and split rules are in
`examples/memsp/open_memory_datasets.py` and `quarl/memsp/split_contract.py`.
