#!/usr/bin/env python3
"""Measure generated-question shift against LoCoMo development questions."""

from __future__ import annotations

import argparse
import glob
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean, median

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import FeatureUnion


TOKENS = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
STOP = {
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "did", "do",
    "does", "for", "from", "had", "has", "have", "he", "her", "his", "how",
    "i", "in", "is", "it", "of", "on", "or", "she", "that", "the", "their",
    "they", "this", "to", "was", "were", "what", "when", "where", "which",
    "who", "why", "with", "would",
}
CATEGORY = {1: "multi_hop", 2: "temporal", 3: "open_domain", 4: "single_hop"}


def tokens(text: object) -> list[str]:
    return TOKENS.findall(str(text).lower())


def content_tokens(text: object) -> set[str]:
    return {token for token in tokens(text) if token not in STOP}


def evidence_overlap(question: str, evidence: str) -> float:
    qtokens = content_tokens(question)
    return len(qtokens & content_tokens(evidence)) / len(qtokens) if qtokens else 0.0


def first_form(question: str) -> str:
    values = tokens(question)
    if not values:
        return "empty"
    if values[0] in {"what", "when", "where", "which", "who", "why", "how"}:
        return values[0]
    if values[0] in {"did", "do", "does", "is", "are", "was", "were", "would", "could", "can"}:
        return "yes_no"
    return "other"


def load_official(path: Path, sample_ids: set[str]) -> list[dict]:
    samples = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for sample in samples:
        if sample["sample_id"] not in sample_ids:
            continue
        turns = {}
        for key, value in sample["conversation"].items():
            if not key.startswith("session_") or key.endswith("_date_time"):
                continue
            for turn in value:
                turns[turn["dia_id"]] = turn["text"]
        for qa in sample.get("qa", []):
            if qa.get("category") not in CATEGORY or qa.get("answer") is None:
                continue
            rows.append({
                "domain": "official",
                "conversation": sample["sample_id"],
                "question": str(qa["question"]),
                "answer": str(qa["answer"]),
                "qtype": CATEGORY[qa["category"]],
                "evidence": " ".join(turns.get(value, "") for value in qa.get("evidence", [])),
            })
    return rows


def load_generated(pattern: str, sample_ids: set[str]) -> tuple[list[dict], int]:
    rows = []
    exposures = 0
    seen: set[tuple[str, str]] = set()
    for path in sorted(glob.glob(pattern)):
        with open(path) as handle:
            for line in handle:
                row = json.loads(line)
                if not row.get("valid") or not row.get("selected_for_solver"):
                    continue
                conversation = str(row["stream_id"]).removeprefix("locomo_")
                if conversation not in sample_ids:
                    continue
                exposures += 1
                key = (conversation, " ".join(str(row["question"]).lower().split()))
                if key in seen:
                    continue
                seen.add(key)
                rows.append({
                    "domain": "generated",
                    "conversation": conversation,
                    "question": str(row["question"]),
                    "answer": str(row["proposed_answer"]),
                    "qtype": str(row["qtype"]),
                    "evidence": " ".join(
                        str(span.get("text", "")) for span in row.get("source_spans", [])
                    ),
                })
    return rows, exposures


def describe(name: str, rows: list[dict]) -> None:
    qlens = [len(tokens(row["question"])) for row in rows]
    alens = [len(tokens(row["answer"])) for row in rows]
    overlaps = [evidence_overlap(row["question"], row["evidence"]) for row in rows]
    qtypes = Counter(row["qtype"] for row in rows)
    forms = Counter(first_form(row["question"]) for row in rows)
    photos = sum("photo" in tokens(row["question"]) or "picture" in tokens(row["question"]) for row in rows)
    counts = sum(
        bool(re.search(r"\b(how many|how often|list|which (?:two|three|activities|things)|what (?:two|three|activities|things))\b", row["question"], re.I))
        for row in rows
    )
    print(f"## {name}: n={len(rows)}")
    print(f"question_tokens mean={fmean(qlens):.3f} median={median(qlens):.3f}")
    print(f"answer_tokens mean={fmean(alens):.3f} median={median(alens):.3f}")
    print(f"question_content_overlap_with_cited_evidence mean={fmean(overlaps):.3f} median={median(overlaps):.3f}")
    print("qtypes " + ", ".join(f"{key}={value/len(rows):.3%}" for key, value in sorted(qtypes.items())))
    print("forms " + ", ".join(f"{key}={value/len(rows):.3%}" for key, value in sorted(forms.items())))
    print(f"photo_or_picture={photos/len(rows):.3%}, count_or_list_proxy={counts/len(rows):.3%}")
    print()


def domain_classifier(official: list[dict], generated: list[dict]) -> None:
    rows = official + generated
    text = [row["question"] for row in rows]
    labels = [0] * len(official) + [1] * len(generated)
    groups = [row["conversation"] for row in rows]
    vectorizer = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=12000, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=12000, sublinear_tf=True)),
    ])
    features = vectorizer.fit_transform(text)
    predictions = [0] * len(rows)
    probabilities = [0.0] * len(rows)
    splitter = GroupKFold(n_splits=len(set(groups)))
    fold_scores = []
    for train, test in splitter.split(features, labels, groups):
        model = LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0)
        model.fit(features[train], [labels[index] for index in train])
        probs = model.predict_proba(features[test])[:, 1]
        preds = (probs >= 0.5).astype(int)
        ytest = [labels[index] for index in test]
        fold_scores.append((
            groups[test[0]], balanced_accuracy_score(ytest, preds), roc_auc_score(ytest, probs)
        ))
        for index, pred, prob in zip(test, preds, probs):
            predictions[index] = int(pred)
            probabilities[index] = float(prob)
    balanced = balanced_accuracy_score(labels, predictions)
    auc = roc_auc_score(labels, probabilities)
    proxy_distance = max(0.0, min(2.0, 4.0 * balanced - 2.0))
    print("## Held-conversation domain classifier")
    print(f"balanced_accuracy={balanced:.4f}, ROC_AUC={auc:.4f}, proxy_A_distance={proxy_distance:.4f}")
    print("folds " + ", ".join(f"{name}:bal_acc={acc:.3f},auc={fold_auc:.3f}" for name, acc, fold_auc in fold_scores))
    final_model = LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0)
    final_model.fit(features, labels)
    feature_names = vectorizer.get_feature_names_out()
    weighted = sorted(zip(final_model.coef_[0], feature_names))
    print("official_markers " + ", ".join(name for _, name in weighted[:15]))
    print("generated_markers " + ", ".join(name for _, name in weighted[-15:][::-1]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--locomo", type=Path, default=Path("data/raw/locomo10.json"))
    parser.add_argument(
        "--generated", default="outputs/train_20260905_arm_a_control/proposer_candidates/step_*.jsonl"
    )
    parser.add_argument("--conversations", default="conv-30,conv-41,conv-43,conv-44,conv-50")
    args = parser.parse_args()
    sample_ids = set(args.conversations.split(","))
    official = load_official(args.locomo, sample_ids)
    generated, exposures = load_generated(args.generated, sample_ids)
    print(f"Generated selected exposures before exact within-conversation dedup: {exposures}")
    print()
    describe("LoCoMo development questions (categories 1-4)", official)
    describe("self-play selected unique questions", generated)
    domain_classifier(official, generated)


if __name__ == "__main__":
    main()
