# Paper data package

This directory contains the exact LoCoMo-derived training, validation, and
locked-test artifacts used by the paper runs. These files are intentionally
tracked even though other generated JSON and Parquet files remain ignored.

## Artifacts

| File | Role | Contents |
| --- | --- | --- |
| `raw/locomo_historical25_unlabeled.json` | Training source | 25 unlabeled historical conversations; conversation text only, with no QA |
| `streams/locomo_sessions_with_hist25.parquet` | Trainer session bank | 717 session rows across the 10 benchmark and 25 historical conversations |
| `streams/locomo_train_conv30_43_hist25.parquet` | Build intermediate | 493 endpoint rows across `conv-30`, `conv-43`, and 25 historical conversations |
| `streams/locomo_train_conv30_43_hist25_kge7.parquet` | Paper training input | 304 endpoint rows across 26 conversations after retaining `extra_info.k >= 7`; this is the canonical recipe's `TRAIN_FILE` |
| `streams/stage4_small_writer_val.parquet` | Validation input | 44 rows for `conv-26` and `conv-49` |
| `streams/stage4_small_writer_test.parquet` | Locked-test input | 180 rows for `conv-41`, `conv-42`, `conv-44`, `conv-47`, `conv-48`, and `conv-50` |

The canonical paper recipe sets:

```bash
TRAIN_FILE=data/streams/locomo_train_conv30_43_hist25_kge7.parquet
SESSIONS_PARQUET=data/streams/locomo_sessions_with_hist25.parquet
VAL_FILE=data/streams/stage4_small_writer_val.parquet
```

The validation and locked-test Parquets contain the conversation windows and
split assignments. They deliberately do not embed benchmark questions. The
evaluation loader reads the LoCoMo annotations from `data/raw/locomo10.json`,
applies the versioned repairs in `quarl/memsp/locomo.py`, and excludes category
5 adversarial questions. This gives 308 scored validation questions and 973
scored locked-test questions. Run `bash scripts/setup_memsp_data.sh` to fetch
the checksum-pinned public annotation file when it is absent.

## Split contract

- Train: `conv-30`, `conv-43`, and the 25 `hist-*` conversations.
- Validation: `conv-26`, `conv-49`.
- Locked test: `conv-41`, `conv-42`, `conv-44`, `conv-47`, `conv-48`,
  `conv-50`.

The executable contract is in `quarl/memsp/split_contract.py` and is checked by
`examples/memsp/check_split_contract.py` before canonical training runs.

## Derivation and integrity

The historical JSON was produced by
`examples/memsp/build_historical_locomo_raw.py`. The session bank and 493-row
training intermediate were produced by
`examples/memsp/build_hist25_training_data.py`. The paper endpoint file was
then produced with:

```bash
python scripts/filter_endpoint_rows.py \
  data/streams/locomo_train_conv30_43_hist25.parquet --min-k 7
```

Verify the committed bytes with:

```bash
sha256sum --check data/SHA256SUMS
```

See `docs/locomo_data_provenance_and_replay.md` for the detailed provenance and
quality audit.

## License and attribution

These data artifacts are derived from LoCoMo and are not covered by the
repository's Apache-2.0 software license. LoCoMo is distributed under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Use of this
data package must follow those terms. The historical JSON also records repairs
made during conversion: one whitespace-only turn was removed and dialogue turn
IDs were renumbered where needed, as detailed in the provenance document.
