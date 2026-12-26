"""The Kaggle session-hour budget (bda.proxy.budget) and the committed plan file. All hours are estimates at 12,985
tok/s; 14 E6 arms (the owner's set, 25 Dec 2026) and the dilution control (26 Dec 2026), so E6 is 30 runs, not the
spec's 32."""
import json
from pathlib import Path

import pytest
import yaml

from bda.proxy import budget
from bda.proxy.budget import Study, load_approved_cuts, load_plan, program_hours, study_hours, walk_cut_order
from bda.proxy.kaggle import estimate_hours

REPO = Path(__file__).resolve().parents[2]
PLAN = REPO / "experiments" / "budget_plan.yaml"
TOK_S = 12_985


@pytest.fixture(scope="module")
def studies() -> dict[str, Study]:
    return {study.name: study for study in load_plan(PLAN)}


def near(low: float, high: float):
    return pytest.approx((low, high), abs=0.01)


def test_run_hours_at_measured_rate():
    calibration = json.loads((REPO / "experiments/E0/calibration.json").read_text(encoding="utf-8"))
    assert round(calibration["kaggle_t4"]["tok_s_for_batch_2"]) == TOK_S
    assert estimate_hours(100_000_000, TOK_S) == pytest.approx(2.2392, abs=1e-4)


def test_pair_sessions_for_long_runs(studies):
    e6, third = studies["E6 sources"], studies["E6 third seeds"]
    arms = yaml.safe_load((REPO / "experiments" / "E6" / "arms.yaml").read_text(encoding="utf-8"))
    assert e6.runs == (100_000_000,) * 2 * sum(arm["included"] for arm in arms) == (100_000_000,) * 30
    assert study_hours(e6, TOK_S) == near(35.69, 35.69)  # 15 sessions of 2.379 h
    assert len(third.runs) == 6  # the top five and the control
    assert study_hours(third, TOK_S) == near(7.14, 7.14)  # 3 sessions


def test_short_runs_packed(studies):
    assert study_hours(studies["E18"], TOK_S) == near(2.63, 2.63)
    assert study_hours(studies["E11 core"], TOK_S) == near(6.03, 6.03)
    e21 = studies["E21 300M"]
    assert study_hours(e21, TOK_S) == near(19.85, 19.85)
    assert e21.cut_runs == (200_000_000,) * 6
    assert study_hours(Study("at 200M", 1, e21.cut_runs), TOK_S) == near(13.44, 13.44)


def test_short_runs_open_a_new_session_at_the_cap():
    # 18 runs of 30M: 8 fit on each GPU under 6.0 h, the last 2 need a second session
    one_run = estimate_hours(30_000_000, TOK_S)
    assert study_hours(Study("s", 1, (30_000_000,) * 18), TOK_S) == near(8 * one_run + 0.1 + one_run + 0.1,
                                                                        8 * one_run + 0.1 + one_run + 0.1)


def test_program_totals(studies):
    hours = program_hours(studies.values(), TOK_S)
    assert hours["tiers"][1] == near(126.71, 126.71)
    assert hours["tiers"][2] == near(27.67, 39.67)
    assert hours["tiers"][3] == near(9.60, 10.60)
    assert hours["total"] == near(163.98, 176.98)


def test_walk_stops_at_first_fit(studies):
    walk = walk_cut_order(studies.values(), TOK_S, usable_h=162.0)
    assert walk["applied"] == [1, 2]
    assert walk["before"] == near(163.98, 176.98)
    assert walk["after"] == near(149.54, 156.54)
    assert walk["slack"] == near(5.46, 12.46)  # (usable - high, usable - low)
    assert {cut: saving[0] for cut, saving in walk["held"].items()} == pytest.approx({3: 6.42, 4: 7.14, 5: 9.36},
                                                                                    abs=0.01)
    tighter = walk_cut_order(studies.values(), TOK_S, usable_h=153.0)
    assert tighter["applied"] == [1, 2, 3]
    assert tighter["after"][1] == pytest.approx(150.12, abs=0.01)


def test_walk_reports_a_shortfall_after_every_cut(studies):
    walk = walk_cut_order(studies.values(), TOK_S, usable_h=81.0)  # 3 weeks: Kaggle work ending 19 Jan
    assert walk["applied"] == [1, 2, 3, 4, 5]
    assert walk["held"] == {}
    assert walk["slack"][0] < 0


def test_walk_with_used_hours(studies):
    walk = walk_cut_order(studies.values(), TOK_S, usable_h=162.0 - 40.0, done=("E6 sources",))
    assert walk["before"] == near(128.30, 141.30)
    assert walk["applied"] == [1, 2]
    assert walk["after"] == near(113.86, 120.86)
    assert all(row["name"] != "E6 sources" for row in walk["rows"])


def test_walk_with_a_partly_run_study(studies):
    # after the pilot and E6-2, 16 of E6's 30 runs exist: only the other 14 are priced, not all 30 again
    walk = walk_cut_order(studies.values(), TOK_S, usable_h=162.0 - 16.8, done=("E6 sources=16",))
    row = next(row for row in walk["rows"] if row["name"] == "E6 sources")
    assert row["runs"] == 14
    assert row["hours"] == near(16.65, 16.65)
    assert walk["applied"] == [1, 2]


@pytest.mark.parametrize("done", [("E6 source",), ("E6 sources=31",), ("E6 sources=x",)])
def test_walk_refuses_a_wrong_done_entry(studies, done):
    with pytest.raises(ValueError, match="E6 source"):
        walk_cut_order(studies.values(), TOK_S, usable_h=162.0, done=done)


def test_cli_prints_the_table_and_the_walk(capsys):
    budget.main(["--plan", str(PLAN), "--tok-s", "12985", "--weekly", "30", "--weeks", "6", "--reserve", "0.10"])
    out = capsys.readouterr().out
    assert "| E6 sources | 1 | 30 × 100M | 35.69 |" in out
    assert "| all |  |  | 163.98–176.98 |" in out
    assert "usable 162.00 session-h" in out
    assert "applied: 1, 2" in out
    assert "149.54–156.54" in out
    assert "cut 3" in out and "6.42" in out
    budget.main(["--plan", str(PLAN), "--tok-s", "12985", "--weekly", "30", "--weeks", "6", "--reserve", "0.10",
                 "--used", "40", "--done", "E6 sources"])
    assert "usable 122.00 session-h" in capsys.readouterr().out


A4_A8 = "E11 A4/A5-12B/A6/A8"
BASE_ARGS = ["--plan", str(PLAN), "--tok-s", "12985", "--weekly", "30", "--weeks", "6", "--reserve", "0.10"]


def test_plan_file_records_the_approved_cuts():
    assert load_approved_cuts(PLAN) == (1, 2)


def test_approved_cuts_are_applied_even_when_the_program_fits_without_them(studies):
    walk = walk_cut_order(studies.values(), TOK_S, usable_h=1000.0, approved=(1, 2))
    assert walk["applied"] == [1, 2]
    assert walk["after"] == near(149.54, 156.54)
    assert set(walk["held"]) == {3, 4, 5}
    tighter = walk_cut_order(studies.values(), TOK_S, usable_h=153.0, approved=(1, 2))
    assert tighter["applied"] == [1, 2, 3]  # the walk goes on from the approved cuts


def test_rewalk_keeps_the_approved_cuts(capsys):
    # the pilot (week 1, in --done only), then E6-2 at 14.3 h: without the approval the walk would stop after cut 1
    # (147.35 <= 147.70)
    budget.main([*BASE_ARGS, "--used", "14.3", "--done", "E6 sources=16"])
    out = capsys.readouterr().out
    assert "usable 147.70 session-h" in out
    assert "| E6 sources | 1 | 14 × 100M | 16.65 |" in out
    assert "applied: 1, 2" in out
    assert "needed: 130.51–137.51" in out


def test_generated_pool_is_not_charged_again(studies, capsys):
    pending = walk_cut_order(studies.values(), TOK_S, usable_h=1000.0, done=(f"{A4_A8}=4",))
    generated = walk_cut_order(studies.values(), TOK_S, usable_h=1000.0, done=(f"{A4_A8}=4",), generated=(A4_A8,))
    hours = {name: next(r["hours"] for r in walk["rows"] if r["name"] == A4_A8)
             for name, walk in (("pending", pending), ("generated", generated))}
    assert hours["pending"] == near(6.58, 13.58)  # 4 runs of 30M left, plus 5-12 h of generation
    assert hours["generated"] == near(1.58, 1.58)
    budget.main([*BASE_ARGS, "--done", f"{A4_A8}=4", "--generated", A4_A8])
    assert f"| {A4_A8} | 2 | 4 × 30M | 1.58 |" in capsys.readouterr().out


def test_generated_in_the_plan_file(tmp_path):
    plan = tmp_path / "plan.yaml"
    plan.write_text("studies:\n  - {name: A, tier: 2, runs: 8, tokens: 30_000_000, generation_h: [5, 12], "
                    "generated: true}\n", encoding="utf-8")
    (study,) = load_plan(plan)
    assert study_hours(study, TOK_S) == near(3.07, 3.07)
    assert load_approved_cuts(plan) == ()


@pytest.mark.parametrize("name", ["E7", "E11 A4"])  # no generation hours; not a study
def test_walk_refuses_a_wrong_generated_name(studies, name):
    with pytest.raises(ValueError, match=name):
        walk_cut_order(studies.values(), TOK_S, usable_h=162.0, generated=(name,))


def test_wrong_approved_cut_is_refused(tmp_path, studies):
    plan = tmp_path / "plan.yaml"
    plan.write_text("approved_cuts: [6]\nstudies: []\n", encoding="utf-8")
    with pytest.raises(ValueError, match="6"):
        load_approved_cuts(plan)


@pytest.mark.parametrize("done", [("E6 sources=2", "E6 sources=4"), ("E6 sources", "E6 sources"), ("E6 sources=0",)])
def test_walk_refuses_a_repeated_or_empty_done_entry(studies, done):
    with pytest.raises(ValueError, match="E6 sources"):
        walk_cut_order(studies.values(), TOK_S, usable_h=162.0, done=done)


def test_cut_shrinks_only_the_runs_left_of_a_partly_run_study(studies):
    walk = walk_cut_order(studies.values(), TOK_S, usable_h=1000.0, done=("E21 300M=4",), approved=(3,))
    row = next(row for row in walk["rows"] if row["name"] == "E21 300M")
    assert (row["runs"], row["tokens"], row["cut_tokens"]) == (2, 300_000_000, 200_000_000)
    assert row["hours"] == near(6.62, 6.62)
    (step,) = walk["steps"]
    assert step["saving"] == near(2.14, 2.14)  # 6.62 at 300M, 4.48 at 200M
