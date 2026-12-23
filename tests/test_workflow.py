"""Tests of the operations, called as PERD calls them."""

import asyncio
import json
import math

import pytest

import workflow


def collect(stream):
    async def run():
        return [item async for item in stream]

    return asyncio.run(run())


async def items(rows):
    for row in rows:
        yield row


def typed(rows, name):
    types = workflow.workflow.ops[name].output_item_types
    return all(tuple(type(v) for v in row) == types for row in rows)


def test_the_operations_are_registered():
    assert sorted(workflow.workflow.ops) == ["audit", "decide", "envelope", "identify", "seeds", "simulate"]


def test_simulate_streams_hours_and_scores():
    rows = collect(workflow.simulate())
    assert typed(rows, "simulate")
    hours = [row for row in rows if row[0] == "hour"]
    assert [row[1] for row in hours] == list(range(1, 141))
    assert {row[13] for row in hours} >= {"TRACKING", "CONSTRAINED"}
    scores = {row[13]: row for row in rows if row[0] == "score"}
    assert set(scores) == {"MPC", "PI", "Operator"}
    assert scores["MPC"][1] == 0 and scores["MPC"][2] == pytest.approx(164.89, abs=0.01)
    assert scores["Operator"][2] == pytest.approx(156.10, abs=0.01)
    assert scores["PI"][1] == 97


def test_simulate_runs_a_custom_scenario_with_the_dataset_model():
    rows = collect(workflow.simulate(scenario="custom", initial_choke=30, target_before=90, target_after=130, change_hour=20, hours=60, seed=5, model_source="dataset"))
    hours = [row for row in rows if row[0] == "hour"]
    assert len(hours) == 60 and hours[0][2] == 90 and hours[-1][2] == 130
    mpc = next(row for row in rows if row[0] == "score" and row[13] == "MPC")
    assert mpc[1] == 0 and mpc[2] == pytest.approx(130, abs=1.0)


def test_seeds_streams_three_scores_per_seed():
    rows = collect(workflow.seeds(count=2))
    assert typed(rows, "seeds")
    assert [(row[1], row[12]) for row in rows] == [(s, n) for s in (101, 102) for n in ("MPC", "PI", "Operator")]
    assert [row[11] for row in rows] == [1.0] * 3 + [2.0] * 3
    assert all(row[10] == 0 for row in rows if row[12] == "MPC")


def test_identify_scores_the_test_hours():
    rows = collect(workflow.identify(fit_hours=70))
    assert typed(rows, "identify")
    channels = [row for row in rows if row[0] == "channel"]
    assert [row[10] for row in channels] == ["Q", "WHP", "FLP", "BHP"]
    assert all(row[4] > row[6] for row in channels)
    hours = [row for row in rows if row[0] == "hour"]
    assert len(hours) == 120 and hours[69][10] == "fit" and hours[70][10] == "test"
    assert math.isnan(hours[0][4]) and not math.isnan(hours[70][4])


def test_identify_reads_an_uploaded_table():
    import choke_control as c

    table = c.read_dataset().drop(columns="Time_hr").to_csv(index=False)
    rows = collect(workflow.identify(table=table, fit_hours=60))
    assert sum(row[0] == "channel" for row in rows) == 4


def test_envelope_answers_json():
    result = json.loads(asyncio.run(workflow.envelope()))
    assert result["plant"]["binding"] == "BHP_min"
    assert result["plant"]["Q"] == pytest.approx(166.2, abs=0.05)
    empty = json.loads(asyncio.run(workflow.envelope(bhp_min=3250.0, whp_min=300.0)))
    assert empty["plant"] is None


def test_decide_keeps_its_state_between_items():
    rows = collect(workflow.decide(items([(120.0, 250.0, 180.0, 3000.0, 40.0, 200.0)] * 3)))
    assert typed(rows, "decide")
    assert rows[0][0] == 45.0 and rows[0][2] == "CONSTRAINED"
    assert rows[1][1] != rows[0][1]


def test_audit_counts_hours():
    result = json.loads(asyncio.run(workflow.audit(items([(250.0, 180.0, 3000.0), (150.0, 100.0, 2800.0)]))))
    assert result["hours"] == 2 and result["violating_hours"] == 1


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda: collect(workflow.simulate(scenario="Z")), "scenario"),
        (lambda: collect(workflow.simulate(bhp_min=3500.0)), "BHP_max must be above"),
        (lambda: collect(workflow.simulate(horizon=0)), "horizon"),
        (lambda: collect(workflow.simulate(model_source="file")), "model_source"),
        (lambda: collect(workflow.seeds(count=0)), "count"),
        (lambda: collect(workflow.identify(fit_hours=5)), "fit_hours"),
        (lambda: collect(workflow.identify(table="x,y\n1,2")), "no column"),
        (lambda: collect(workflow.decide(items([(120.0, 250.0, 180.0, 3000.0, 140.0, 200.0)]))), "choke"),
        (lambda: asyncio.run(workflow.envelope(backoff=-1.0)), "backoff"),
    ],
)
def test_bad_arguments_are_refused(call, message):
    with pytest.raises(ValueError, match=message):
        call()


def test_an_error_in_the_thread_reaches_the_caller():
    def failing():
        yield 1
        raise ValueError("broken")

    with pytest.raises(ValueError, match="broken"):
        collect(workflow._from_thread(failing()))
