import importlib.util
from pathlib import Path


_REPORT_PATH = (
    Path(__file__).resolve().parents[1] / "scripts" / "report_inference_audit.py"
)
_SPEC = importlib.util.spec_from_file_location("report_inference_audit", _REPORT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
summarize_proposer = _MODULE.summarize_proposer


def test_selected_questions_per_dialog_includes_zero_acceptance_dialogs():
    records = [
        {
            "dialog_idx": 0,
            "qtype": "single_hop",
            "valid": True,
            "selected_for_solver": True,
            "proposer_trainable": True,
            "eligible_for_role_training": True,
        },
        {
            "dialog_idx": 0,
            "qtype": "temporal",
            "valid": True,
            "selected_for_solver": True,
            "proposer_trainable": True,
            "eligible_for_role_training": True,
        },
        {
            "dialog_idx": 1,
            "qtype": "multi_hop",
            "valid": False,
            "selected_for_solver": False,
            "proposer_trainable": False,
            "eligible_for_role_training": False,
        },
    ]

    counts = summarize_proposer(records)["selected_questions_per_dialog"]

    assert counts == {"mean": 1.0, "min": 0, "max": 2, "dialogs": 2}
