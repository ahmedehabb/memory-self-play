"""Pure graph-discovery mechanics for variable-arity raw-session questions."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from itertools import combinations

from quarl.memsp.multihop_graph import parse_graph_plan
from quarl.memsp.multihop_literal import evidence_labels


def node_uid(node: dict) -> str:
    """Stable identity for one extracted atomic value within a candidate set."""
    return json.dumps([
        sorted(node["evidence_ids"]),
        " ".join(str(node["support_quote"]).casefold().split()),
        " ".join(str(node["answer_component"]).casefold().split()),
    ], ensure_ascii=False)


def node_position(node: dict, spans: list[dict]) -> tuple[int, int, str]:
    """Chronology from immutable provenance, never retrieval/model list order."""
    label_to_span = evidence_labels(spans)
    positions = []
    for label in node["evidence_ids"]:
        span_id = str(label_to_span[label])
        match = re.fullmatch(r"s(\d+):(\d+)", span_id)
        if match:
            positions.append((int(match.group(1)), int(match.group(2)), span_id))
        else:
            positions.append((
                10**9 if node.get("source_kind") == "current" else 0,
                0, span_id,
            ))
    return max(positions)


def candidate_edge_tasks(candidate_sets: list[dict]) -> list[dict]:
    """Enumerate every chronological node pair, including historical chains."""
    edge_tasks = []
    for task in candidate_sets:
        if task["node_status"] != "graph_nodes_extracted":
            continue
        nodes = {}
        for candidate in task["node_extraction_parsed"]["candidates"]:
            for node in (candidate["historical_node"], candidate["current_node"]):
                nodes.setdefault(node_uid(node), node)
        ordered = sorted(nodes.items(), key=lambda item: (
            node_position(item[1], task["spans"]), item[0],
        ))
        for (left_uid, left), (right_uid, right) in combinations(ordered, 2):
            if set(left["evidence_ids"]) & set(right["evidence_ids"]):
                continue
            left_position = node_position(left, task["spans"])
            right_position = node_position(right, task["spans"])
            if left_position == right_position:
                continue
            if left_position > right_position:
                left_uid, right_uid, left, right = right_uid, left_uid, right, left
            edge_tasks.append({
                "edge_idx": len(edge_tasks),
                "candidate_set_idx": task["candidate_set_idx"],
                "stream_id": task["stream_id"],
                "session_index": task.get("session_index"),
                "window_id": task.get("window_id"),
                "spans": task["spans"],
                "earlier_node_uid": left_uid,
                "later_node_uid": right_uid,
                "earlier_node": left,
                "later_node": right,
            })
    return edge_tasks


def _wire_node(node: dict, node_id: str) -> dict:
    wired = {
        "node_id": node_id,
        "evidence_ids": list(node["evidence_ids"]),
        "support_quote": node["support_quote"],
        "answer_component": node["answer_component"],
    }
    if str(node.get("subject", "")).strip():
        wired["subject"] = str(node["subject"]).strip()
    return wired


def connected_graph_plans(edge_tasks: list[dict]) -> tuple[list[dict], Counter]:
    """Materialize every 2--N connected DAG that reaches the current sink."""
    grouped = defaultdict(list)
    for task in edge_tasks:
        grouped[task["candidate_set_idx"]].append(task)
    proposals, build_status = [], Counter()
    for parent_idx, edges in grouped.items():
        nodes = {}
        for edge in edges:
            nodes[edge["earlier_node_uid"]] = edge["earlier_node"]
            nodes[edge["later_node_uid"]] = edge["later_node"]
        current_uids = {
            uid for uid, node in nodes.items()
            if node.get("source_kind") == "current"
        }
        if len(current_uids) != 1:
            build_status["candidate_without_unique_current"] += 1
            continue
        current_uid = next(iter(current_uids))
        ordered_uids = sorted(nodes, key=lambda uid: (
            node_position(nodes[uid], edges[0]["spans"]), uid,
        ))
        for arity in range(2, len(ordered_uids) + 1):
            for subset_tuple in combinations(ordered_uids, arity):
                subset = set(subset_tuple)
                if current_uid not in subset:
                    continue
                evidence_groups = [set(nodes[uid]["evidence_ids"]) for uid in subset]
                if any(
                    left & right
                    for index, left in enumerate(evidence_groups)
                    for right in evidence_groups[index + 1:]
                ):
                    build_status["overlapping_node_provenance"] += 1
                    continue
                eligible = sorted((
                    edge for edge in edges
                    if edge["earlier_node_uid"] in subset
                    and edge["later_node_uid"] in subset
                ), key=lambda edge: edge["edge_idx"])
                # Reverse traversal chooses one verified outgoing edge per
                # node, yielding a minimal arborescence into the current sink.
                reached, parent_edges = {current_uid}, {}
                changed = True
                while changed:
                    changed = False
                    for edge in eligible:
                        earlier_uid = edge["earlier_node_uid"]
                        later_uid = edge["later_node_uid"]
                        if later_uid in reached and earlier_uid not in reached:
                            reached.add(earlier_uid)
                            parent_edges[earlier_uid] = edge
                            changed = True
                if reached != subset:
                    build_status["no_directed_path_to_current"] += 1
                    continue
                node_ids = {
                    uid: f"N{index + 1}" for index, uid in enumerate(subset_tuple)
                }
                chosen_edges = [
                    parent_edges[uid] for uid in subset_tuple if uid != current_uid
                ]
                wire = {
                    "decision": "compose",
                    "nodes": [
                        _wire_node(nodes[uid], node_ids[uid]) for uid in subset_tuple
                    ],
                    "edges": [{
                        "from_node": node_ids[edge["earlier_node_uid"]],
                        "to_node": node_ids[edge["later_node_uid"]],
                        "relation_kind": edge["edge_verdict"]["relation_kind"],
                        "shared_scope": edge["edge_verdict"]["shared_scope"],
                    } for edge in chosen_edges],
                }
                status, plan = parse_graph_plan(
                    json.dumps(wire, ensure_ascii=False), edges[0]["spans"],
                )
                build_status[status] += 1
                if status != "planned":
                    continue
                proposals.append({
                    "candidate_set_idx": parent_idx,
                    "stream_id": edges[0]["stream_id"],
                    "session_index": edges[0].get("session_index"),
                    "window_id": edges[0].get("window_id"),
                    "spans": edges[0]["spans"],
                    "plan_status": status,
                    "plan": plan,
                    "construction": "verified_connected_edge_graph",
                    "source_edge_indices": [
                        edge["edge_idx"] for edge in chosen_edges
                    ],
                })
    return proposals, build_status
