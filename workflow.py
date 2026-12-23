"""Autonomous choke control as a PERD workflow.

The operations serve the constrained model predictive controller (MPC) of Rahul Paul's autonomous choke controller. ``simulate`` runs the MPC on the bundled well simulator beside two benchmarks, a PI rate loop and a cautious operator. ``seeds`` repeats a scenario over several noise seeds. ``identify`` scores the control models on hours of the reference dataset that the fit never saw. ``envelope`` reports the feasible choke window and the maximum safe rate. ``decide`` runs the controller on a live stream of measurements, and ``audit`` counts the hours outside the limits in a logged series. The method lives in ``choke_control.py`` and in ``src/``.

Importing this module trains nothing and reads no data. The heavy imports happen inside the operations.
"""

from __future__ import annotations

import asyncio
import json
import threading
from typing import Any, AsyncIterator, Iterator

from perd_worker import WorkflowStreamInput, WorkflowStreamOutput, workflow

NAN = float("nan")


async def _from_thread(items: Iterator[Any]) -> AsyncIterator[Any]:
    """Run a blocking iterator in a thread, so the worker stays responsive.

    The thread stops at its next item after the caller cancels the job.
    """
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[Any] = asyncio.Queue()
    cancelled = threading.Event()
    finished = object()

    def work() -> None:
        try:
            for item in items:
                if cancelled.is_set():
                    return
                loop.call_soon_threadsafe(queue.put_nowait, item)
        finally:
            if not cancelled.is_set():
                loop.call_soon_threadsafe(queue.put_nowait, finished)

    task = asyncio.ensure_future(asyncio.to_thread(work))
    try:
        while (item := await queue.get()) is not finished:
            yield item
        await task  # raises the error of the thread, if any
    finally:
        cancelled.set()


def _limits(whp_min: float, whp_max: float, flp_min: float, flp_max: float, bhp_min: float, bhp_max: float) -> dict:
    return {"WHP_min": whp_min, "WHP_max": whp_max, "FLP_min": flp_min, "FLP_max": flp_max, "BHP_min": bhp_min, "BHP_max": bhp_max}


def _scenario(c: Any, scenario: str, seed: int, initial_choke: float, target_before: float, target_after: float, change_hour: int, hours: int) -> Any:
    if scenario == "custom":
        return c.custom_scenario(initial_choke, target_before, target_after, change_hour, hours, max(seed, 0))
    return c.scenario_of(scenario, seed)


def _score_row(seed: int, number: int, s: Any) -> tuple:
    return (
        "score", seed, s.mean_rate_last30, s.total_oil_bbl, s.min_WHP, s.min_FLP, s.min_BHP,
        s.worst_excursion_psi, s.choke_travel_pct, s.offset_last30, float(s.violating_hours), float(number), s.controller,
    )


def _simulate(c: Any, case: Any, model: Any, env: Any, cfg: Any) -> Iterator[tuple]:
    runs: dict[str, list] = {name: [] for name in c.CONTROLLERS}
    for mpc, pi, op in c.compare(case, model, env, cfg):
        for name, hour in zip(c.CONTROLLERS, (mpc, pi, op)):
            runs[name].append(hour)
        yield (
            "hour", mpc.hour, mpc.target, mpc.achievable, mpc.choke, mpc.Q, mpc.WHP, mpc.FLP, mpc.BHP,
            pi.Q, pi.BHP, op.Q, op.BHP, mpc.mode,
        )
    for name in c.CONTROLLERS:
        s = c.score(name, runs[name], env, case.initial_choke)
        yield (
            "score", s.violating_hours, s.mean_rate_last30, s.total_oil_bbl, s.min_WHP, s.min_FLP, s.min_BHP,
            s.worst_excursion_psi, s.choke_travel_pct, s.offset_last30, NAN, NAN, NAN, name,
        )


@workflow.output_stream
async def simulate(
    scenario: str = "C",
    seed: int = -1,
    initial_choke: float = 40.0,
    target_before: float = 120.0,
    target_after: float = 200.0,
    change_hour: int = 30,
    hours: int = 140,
    horizon: int = 40,
    move_weight: float = 15.0,
    backoff: float = 5.0,
    model_source: str = "step_test",
    whp_min: float = 200.0,
    whp_max: float = 320.0,
    flp_min: float = 140.0,
    flp_max: float = 210.0,
    bhp_min: float = 2850.0,
    bhp_max: float = 3300.0,
) -> WorkflowStreamOutput[str, int, float, float, float, float, float, float, float, float, float, float, float, str]:
    """Run the MPC, the PI benchmark and the operator benchmark on the simulated well, hour by hour.

    ``scenario`` is ``"A"`` (start-up), ``"B"`` (target change), ``"C"`` (infeasible target), ``"RECOVERY"`` (start outside the envelope) or ``"custom"``. The custom scenario reads ``initial_choke`` in percent, ``target_before`` and ``target_after`` in bbl/hr, ``change_hour`` and ``hours``. A negative ``seed`` keeps the noise seed of the original study. The three controllers see the same plant, the same noise and the same ramp limit of 5 % per hour. ``model_source`` is ``"step_test"`` for the model of the original study or ``"dataset"`` for a model identified from the bundled reference dataset. The six limits are in psi.

    The answers are rows of 14 fields, and field 0 names their kind.

    - ``("hour", hour, target, achievable, MPC choke, MPC Q, MPC WHP, MPC FLP, MPC BHP, PI Q, PI BHP, operator Q, operator BHP, MPC mode)``
    - ``("score", violating hours, mean rate of the last 30 h, total oil, min WHP, min FLP, min BHP, worst excursion, choke travel, offset, nan, nan, nan, controller)``

    The pressures and rates are the true plant state, without measurement noise, so the audit is strict.
    """
    import choke_control as c

    env = c.envelope_of(_limits(whp_min, whp_max, flp_min, flp_max, bhp_min, bhp_max))
    cfg = c.config_of(horizon, move_weight, backoff)
    case = _scenario(c, scenario, seed, initial_choke, target_before, target_after, change_hour, hours)
    if model_source not in c.MODEL_SOURCES:
        raise ValueError(f"model_source must be 'step_test' or 'dataset', not {model_source!r}.")
    model = await asyncio.to_thread(c.model_of, model_source)
    async for row in _from_thread(_simulate(c, case, model, env, cfg)):
        yield row


@workflow.output_stream
async def seeds(
    scenario: str = "C",
    first_seed: int = 101,
    count: int = 10,
    initial_choke: float = 40.0,
    target_before: float = 120.0,
    target_after: float = 200.0,
    change_hour: int = 30,
    hours: int = 140,
    horizon: int = 40,
    move_weight: float = 15.0,
    backoff: float = 5.0,
    model_source: str = "step_test",
    whp_min: float = 200.0,
    whp_max: float = 320.0,
    flp_min: float = 140.0,
    flp_max: float = 210.0,
    bhp_min: float = 2850.0,
    bhp_max: float = 3300.0,
) -> WorkflowStreamOutput[str, int, float, float, float, float, float, float, float, float, float, float, str]:
    """Repeat one scenario over ``count`` noise seeds from ``first_seed`` and score the three controllers.

    The original study tuned the MPC on Scenario C with seed 3 and swept seeds 1 to 10. The default seeds 101 to 110 are new to the controller. The other arguments are those of ``simulate``.

    The answers are ``("score", seed, mean rate of the last 30 h, total oil, min WHP, min FLP, min BHP, worst excursion, choke travel, offset, violating hours, number of the seed in the sweep, controller)``.
    """
    import choke_control as c

    c.check_number("count", count, 1, 200)
    c.check_number("first_seed", first_seed, 0, 2**31 - 1 - count)
    env = c.envelope_of(_limits(whp_min, whp_max, flp_min, flp_max, bhp_min, bhp_max))
    cfg = c.config_of(horizon, move_weight, backoff)
    case = _scenario(c, scenario, first_seed, initial_choke, target_before, target_after, change_hour, hours)
    if model_source not in c.MODEL_SOURCES:
        raise ValueError(f"model_source must be 'step_test' or 'dataset', not {model_source!r}.")
    model = await asyncio.to_thread(c.model_of, model_source)
    sweep = c.seed_sweep(case, list(range(first_seed, first_seed + count)), model, env, cfg)
    async for seed, s in _from_thread(sweep):
        yield _score_row(seed, seed - first_seed + 1, s)


def _identify(c: Any, table: str, fit_hours: int) -> Iterator[tuple]:
    data = c.read_dataset(table)
    scores, runs = c.validate_models(data, fit_hours)
    for s in scores:
        yield (
            "channel", fit_hours, s.tau_h, s.gain_at_50, s.r2_step_test_model, s.r2_dataset_model, s.r2_last_value,
            s.rmse_step_test_model, s.rmse_dataset_model, s.rmse_last_value, s.channel,
        )
    keys = c.OUTPUTS
    for i, (hour, choke) in enumerate(zip(data["Time_hr"], data["Choke_pct"])):
        split = "fit" if i < fit_hours else "test"
        yield (
            "hour", int(hour), float(choke),
            float(data[keys[0]].iloc[i]), float(runs["step"][keys[0]][i]), float(runs["dataset"][keys[0]][i]),
            float(data[keys[3]].iloc[i]), float(runs["step"][keys[3]][i]), float(runs["dataset"][keys[3]][i]),
            float(data[keys[1]].iloc[i]), split,
        )


@workflow.output_stream
async def identify(table: str = "", fit_hours: int = 70) -> WorkflowStreamOutput[str, int, float, float, float, float, float, float, float, float, str]:
    """Score the control models on the hours of a dataset after ``fit_hours``.

    ``table`` is CSV text with the columns Choke_pct, OilRate_bbl_hr, WHP_psi, FLP_psi and BHP_psi, one row per hour. Empty, it stands for the bundled reference dataset of the hackathon. Three predictors run open loop over the test hours from the last fit hour. The first is the model of the original study, identified from a step test on the simulator. The second is a model identified from the fit hours of the table. The third holds the last measured value.

    The answers are rows of 11 fields, and field 0 names their kind.

    - ``("channel", fit hours, tau of the table model, its gain at 50 %, R2 step-test model, R2 table model, R2 last value, RMSE step-test model, RMSE table model, RMSE last value, channel)``
    - ``("hour", hour, choke, measured Q, Q of the step-test model, Q of the table model, measured BHP, BHP of the step-test model, BHP of the table model, measured WHP, "fit" or "test")``
    """
    import choke_control as c

    async for row in _from_thread(_identify(c, table, fit_hours)):
        yield row


@workflow.unary
async def envelope(
    backoff: float = 5.0,
    model_source: str = "step_test",
    whp_min: float = 200.0,
    whp_max: float = 320.0,
    flp_min: float = 140.0,
    flp_max: float = 210.0,
    bhp_min: float = 2850.0,
    bhp_max: float = 3300.0,
) -> str:
    """Report the feasible choke window, the maximum safe oil rate and the binding limit, as JSON text.

    ``plant`` holds the answer of the simulator itself, and ``controller`` the answer of the control model after the back-off of ``backoff`` psi. ``plant`` is null when no choke opening satisfies all six limits.
    """
    import choke_control as c

    env = c.envelope_of(_limits(whp_min, whp_max, flp_min, flp_max, bhp_min, bhp_max))
    cfg = c.config_of(backoff=backoff)
    if model_source not in c.MODEL_SOURCES:
        raise ValueError(f"model_source must be 'step_test' or 'dataset', not {model_source!r}.")
    model = await asyncio.to_thread(c.model_of, model_source)
    summary = await asyncio.to_thread(c.envelope_summary, env, model, cfg)
    return json.dumps(summary)


@workflow.bi_di
async def decide(
    measurements: WorkflowStreamInput[float, float, float, float, float, float],
    horizon: int = 40,
    move_weight: float = 15.0,
    backoff: float = 5.0,
    model_source: str = "step_test",
    whp_min: float = 200.0,
    whp_max: float = 320.0,
    flp_min: float = 140.0,
    flp_max: float = 210.0,
    bhp_min: float = 2850.0,
    bhp_max: float = 3300.0,
) -> WorkflowStreamOutput[float, float, str, int, str]:
    """Run the controller on a live well, one control interval per input item.

    The input items are ``(oil rate in bbl/hr, WHP, FLP, BHP in psi, measured choke in %, target rate in bbl/hr)``, one per hour. The controller keeps its disturbance estimate and its bad-data history between items, as on a real well. The answers are ``(choke command in %, achievable rate in bbl/hr, mode, feasible plans, active limits)``.
    """
    import choke_control as c

    env = c.envelope_of(_limits(whp_min, whp_max, flp_min, flp_max, bhp_min, bhp_max))
    cfg = c.config_of(horizon, move_weight, backoff)
    if model_source not in c.MODEL_SOURCES:
        raise ValueError(f"model_source must be 'step_test' or 'dataset', not {model_source!r}.")
    model = await asyncio.to_thread(c.model_of, model_source)
    session = c.Session(model, env, cfg)
    async for item in measurements:
        yield session.decide(*(float(value) for value in item))


@workflow.input_stream
async def audit(
    pressures: WorkflowStreamInput[float, float, float],
    whp_min: float = 200.0,
    whp_max: float = 320.0,
    flp_min: float = 140.0,
    flp_max: float = 210.0,
    bhp_min: float = 2850.0,
    bhp_max: float = 3300.0,
) -> str:
    """Count the hours outside the limits in a logged series of ``(WHP, FLP, BHP)`` in psi, and answer with JSON text."""
    import choke_control as c

    env = c.envelope_of(_limits(whp_min, whp_max, flp_min, flp_max, bhp_min, bhp_max))
    rows = [tuple(float(value) for value in item) async for item in pressures]
    return json.dumps(c.audit(rows, env))
