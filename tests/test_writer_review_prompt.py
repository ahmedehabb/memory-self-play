from quarl.memsp.stage2_prompts import writer_review_messages


def test_writer_review_receives_atomic_bank_budget():
    messages = writer_review_messages(
        memory="- [m1] existing fact",
        sessions="[Session s2]\n[span_id=s2:1] A: new fact",
        draft='{"add":[],"update":[],"delete":[]}',
        diagnostic='{"contract_valid":true}',
        unreferenced_spans=["s2:1"],
        budget=2500,
        bank_tokens=2200,
        bank_entries=40,
    )
    task = messages[-1]["content"]
    assert "2200 of 2500 tokens already used (40 entries total)" in task
    assert "if its resulting bank exceeds 2500 tokens" in task
