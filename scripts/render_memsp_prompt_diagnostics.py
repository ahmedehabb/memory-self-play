#!/usr/bin/env python3
"""Render the six production MemSP prompt shapes with fictional live data."""

from __future__ import annotations

import argparse
from pathlib import Path

from quarl.memsp.live_proposer import build_proposer_row
from quarl.memsp.multihop_search_proposer import build_multihop_search_row
from quarl.memsp.stage2_prompts import (
    WRITER_OPS_SYSTEM,
    WRITER_STATIC_RULES,
    WRITER_TASK_TEMPLATE,
    writer_ops_messages,
    writer_output_contract_text,
    writer_update_guidance_text,
)
from quarl.trainer.ppo.memsp_ray_trainer import (
    MemSPRayTrainer,
    SOLVER_FIXED_INCONTEXT_EXAMPLE,
    solver_search_messages,
)


def dump_messages(messages: list[dict]) -> str:
    chunks = []
    for index, message in enumerate(messages):
        content = str(message["content"])
        chunks.append(
            f"----- [{index}] role: {message['role']} (len={len(content)} chars) -----\n"
            f"{content}"
        )
    total = sum(len(str(message["content"])) for message in messages)
    chunks.append(f"===== TOTAL: {total} chars across {len(messages)} messages =====")
    return "\n\n".join(chunks) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)

    current = [
        {
            "span_id": f"s2:{index}",
            "session_id": "s2",
            "timestamp": "1 Feb 2023",
            "text": text,
            "source_kind": "current",
        }
        for index, text in enumerate(
            [
                "Mel: Mel moved with Rex to Munich on 3 March 2022.",
                "Jon: Jon asked how Rex likes Munich.",
                "Mel: Rex loves the Munich park.",
                "Jon: Jon plans to visit.",
                "Mel: Mel bought a red bicycle.",
            ],
            1,
        )
    ]

    writer_system = WRITER_OPS_SYSTEM + "\n\n" + WRITER_STATIC_RULES.format(
        budget=512,
        output_contract=writer_output_contract_text(),
        update_guidance=writer_update_guidance_text(),
    )
    writer_task = WRITER_TASK_TEMPLATE.format(
        bank_tokens=40,
        budget=512,
        bank_entries=2,
        shown_entries=2,
        memory=(
            "- [m7] CURRENT: Mel adopted Rex in Berlin\n"
            "- [m8] CURRENT: Rex is a husky"
        ),
        sessions=(
            "[Session s2 — 1 Feb 2023]\n"
            + "\n".join(
                f"[span_id=s2:{index}] {span['text']}"
                for index, span in enumerate(current, 1)
            )
        ),
    )
    prompts: dict[str, list[dict]] = {
        "01_writer.txt": writer_ops_messages(
            writer_task, native_thinking=True, system_prompt=writer_system
        )
    }

    search_question = MemSPRayTrainer._solver_typed_question({
        "q": "When did Mel move to Munich with Rex?",
        "qtype": "temporal",
    })
    search_system = (
        MemSPRayTrainer.SOLVER_SYSTEM
        + "\n\n" + MemSPRayTrainer._solver_qtype_system_rule("temporal")
        + "\n\n" + MemSPRayTrainer.SOLVER_SEARCH_RULES
    )
    prompts["02_solver_search_mode.txt"] = solver_search_messages(
        search_system,
        MemSPRayTrainer.SOLVER_SEARCH_TEMPLATE.format(question=search_question),
    )

    fixed_question = MemSPRayTrainer._solver_typed_question({
        "q": "What color bicycle did Mel buy?",
        "qtype": "single_hop",
    })
    fixed_system = (
        MemSPRayTrainer.SOLVER_SYSTEM
        + "\n\n" + MemSPRayTrainer._solver_qtype_system_rule("single_hop")
        + "\n\n" + MemSPRayTrainer.SOLVER_FIXED_MEMORY_RULES
        + "\n\n" + SOLVER_FIXED_INCONTEXT_EXAMPLE
    )
    prompts["03_solver_fixed_memory_mode.txt"] = [
        {"role": "system", "content": fixed_system},
        {
            "role": "user",
            "content": MemSPRayTrainer.SOLVER_TEMPLATE.format(
                memory=(
                    "- [m7] CURRENT: Mel adopted Rex in Berlin\n"
                    "- [m9] CURRENT: Mel bought a red bicycle"
                ),
                question=fixed_question,
            ),
        },
    ]

    for filename, qtype in (
        ("04_proposer_single_hop.txt", "single_hop"),
        ("05_proposer_temporal.txt", "temporal"),
    ):
        prompts[filename] = build_proposer_row(
            "dummy-window",
            "dummy-stream",
            qtype,
            current,
            0,
            context_spans=current,
        )["prompt"]

    current_pool = "\n".join(
        f"[C{index} | timestamp={span['timestamp']}] {span['text']}"
        for index, span in enumerate(current, 1)
    )
    prompts["06_proposer_multi_hop.txt"] = build_multihop_search_row(
        "dummy-window",
        "dummy-stream",
        0,
        current_pool,
        "dummy-episode",
    )["prompt"]

    for filename, messages in prompts.items():
        (args.output_dir / filename).write_text(
            dump_messages(messages), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
