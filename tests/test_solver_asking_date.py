"""The solver sees the date its question is asked on (user 10-10: "solver we should show current time where we ask
the question"), in every demonstration and on every live row, training and validation."""
import re

from quarl.trainer.ppo import memsp_ray_trainer as T


def test_asking_line():
    assert T.solver_asking_line("1:56 pm on 8 May, 2023") == "The question is asked on Monday, 8 May 2023."
    assert T.solver_asking_line("") == "" and T.solver_asking_line(None) == ""


def test_demonstrations_show_an_asking_date_after_their_memory():
    for text in (T.SOLVER_SEARCH_DEMO_A_USER, T.SOLVER_SEARCH_DEMO_B_USER, T.SOLVER_SEARCH_DEMO_C_USER,
                 T.SOLVER_FIXED_INCONTEXT_EXAMPLE, T.SOLVER_PROTOCOL_EXAMPLE):
        assert re.search(r"The question is asked on [A-Z][a-z]+day, \d{1,2} [A-Z][a-z]+ \d{4}\.", text), text[:120]


def test_live_rows_carry_the_asking_date():
    src = open(T.__file__).read()
    body = src[src.index("    def _assemble_solver_branches("):]
    body = body[: body.index("\n    def ", 10)]
    # one place, after every template branch, so search, fixed and verification rows all carry it
    assert body.count("solver_asking_line(q.get(\"asked_on\"))") == 1
    assert "user = asking_line + \"\\n\" + user" in body
    # validation questions are asked at the end of the conversation the memory covers
    assert "val_asked_on = str((writer_sessions[-1] or {}).get(\"timestamp\", \"\"))" in src
