"""Constrained model predictive control of a production choke, as a plain Python module.

This module wraps the study code of Rahul Paul's autonomous choke controller in ``src/``. The simulator, the identification, the controller and the two baseline controllers stay in their original files, and this module adds the parts a workflow needs.

- Operating envelopes built from six numbers, with checks.
- Closed-loop runs of the MPC, the PI baseline and the operator baseline, one hour at a time.
- Scores across several noise seeds.
- A model identified from the bundled reference dataset, scored on hours that the fit never saw.
- A stateful controller session that takes one set of measurements at a time.

The module imports without PERD.
"""

from __future__ import annotations

import io
import math
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterator

import numpy as np

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from baselines import PIConfig, PIController, operator_choke  # noqa: E402
from controller import ChokeMPC, MPCConfig  # noqa: E402
from identification import OUTPUTS, PlantModel, _simulate_channel, identify, run_step_test  # noqa: E402
from simulator import OperatingEnvelope, WellSimulator, max_safe_rate  # noqa: E402

Q_KEY, WHP_KEY, FLP_KEY, BHP_KEY = OUTPUTS
DATASET = ROOT / "data" / "Autonomous_Choke_Control_Simulated_Dataset.csv"
DATASET_COLUMNS = ("Time_hr", "Choke_pct", "OilRate_bbl_hr", "WHP_psi", "FLP_psi", "BHP_psi")
CONTROLLERS = ("MPC", "PI", "Operator")
LIMIT_NAMES = ("WHP_min", "WHP_max", "FLP_min", "FLP_max", "BHP_min", "BHP_max")
DEFAULT_LIMITS = {"WHP_min": 200.0, "WHP_max": 320.0, "FLP_min": 140.0, "FLP_max": 210.0, "BHP_min": 2850.0, "BHP_max": 3300.0}
MODEL_SOURCES = ("step_test", "dataset")
MAX_HOURS = 2000


@dataclass(frozen=True)
class Scenario:
    """A closed-loop scenario with a start choke, a target schedule and a noise seed."""

    name: str
    initial_choke: float
    hours: int
    seed: int
    target_before: float
    target_after: float
    change_hour: int

    def target(self, hour: int) -> float:
        """Requested oil rate in bbl/hr at the control interval ``hour``."""
        return self.target_before if hour < self.change_hour else self.target_after


#: The scenarios of the original study, with their original seeds.
SCENARIOS = {
    "A": Scenario("A", 18.0, 90, 1, 100.0, 100.0, 0),
    "B": Scenario("B", 32.0, 140, 2, 100.0, 150.0, 40),
    "C": Scenario("C", 40.0, 140, 3, 120.0, 200.0, 30),
    "RECOVERY": Scenario("RECOVERY", 10.0, 90, 1, 100.0, 100.0, 0),
}


# ----------------------------------------------------------------------- checks
def check_number(name: str, value: float, low: float, high: float) -> None:
    """Raise ``ValueError`` unless ``value`` is finite and inside ``[low, high]``."""
    if not (isinstance(value, (int, float)) and math.isfinite(value) and low <= value <= high):
        raise ValueError(f"{name} must lie between {low} and {high}, not {value}.")


def envelope_of(limits: dict | None = None) -> OperatingEnvelope:
    """An operating envelope from the six pressure limits in psi."""
    values = dict(DEFAULT_LIMITS, **(limits or {}))
    for name in LIMIT_NAMES:
        check_number(name, values[name], 0.0, 10000.0)
    env = OperatingEnvelope(**{name: float(values[name]) for name in LIMIT_NAMES}, source="call")
    for tag in ("WHP", "FLP", "BHP"):
        low, high = values[f"{tag}_min"], values[f"{tag}_max"]
        if not high > low:
            raise ValueError(f"{tag}_max must be above {tag}_min, not {high} against {low}. Swap or widen the two limits.")
    return env


def config_of(horizon: int = 40, move_weight: float = 15.0, backoff: float = 5.0) -> MPCConfig:
    """MPC tuning with the three settings the page exposes, and the original values elsewhere."""
    check_number("horizon", horizon, 2, 200)
    check_number("move_weight", move_weight, 0.0, 10000.0)
    check_number("backoff", backoff, 0.0, 100.0)
    return MPCConfig(P=int(horizon), w_move=float(move_weight), backoff=float(backoff))


# ------------------------------------------------------------------------- data
def read_dataset(text: str = "") -> "pd.DataFrame":  # noqa: F821
    """The reference dataset as a table, from CSV text or from the bundled file when ``text`` is empty."""
    import pandas as pd

    if not text.strip():
        return pd.read_csv(DATASET)
    try:
        table = pd.read_csv(io.StringIO(text))
    except Exception as error:  # pandas raises several parser errors
        raise ValueError(f"The table is not readable CSV text ({error}).") from error
    missing = [name for name in DATASET_COLUMNS[1:] if name not in table.columns]
    if missing:
        raise ValueError(f"The table has no column {', '.join(missing)}. It needs {', '.join(DATASET_COLUMNS[1:])}, one row per hour.")
    table = table[list(DATASET_COLUMNS[1:])].apply(pd.to_numeric, errors="coerce")
    if table.isna().any().any():
        raise ValueError("The table has empty or non-numeric cells. Fill them or remove the rows.")
    if len(table) < 20:
        raise ValueError(f"The table has {len(table)} rows, and the identification needs at least 20 hourly rows.")
    table.insert(0, "Time_hr", np.arange(len(table), dtype=float))
    return table


# ----------------------------------------------------------------------- models
@lru_cache(maxsize=8)
def step_test_model(seed: int = 7) -> PlantModel:
    """The control model of the original study, identified from a designed step test on the simulator."""
    return identify(run_step_test(seed=seed))


def dataset_model(table: "pd.DataFrame", fit_hours: int | None = None) -> PlantModel:  # noqa: F821
    """A control model identified from the first ``fit_hours`` rows of a dataset, or from all of them."""
    rows = table if fit_hours is None else table.iloc[:fit_hours]
    return identify(rows.reset_index(drop=True))


@lru_cache(maxsize=2)
def bundled_dataset_model() -> PlantModel:
    """A control model identified from the whole bundled reference dataset."""
    return dataset_model(read_dataset())


def model_of(source: str) -> PlantModel:
    """The control model named by ``source``, ``"step_test"`` or ``"dataset"``."""
    if source == "step_test":
        return step_test_model()
    if source == "dataset":
        return bundled_dataset_model()
    raise ValueError(f"model_source must be 'step_test' or 'dataset', not {source!r}.")


def free_run(model: PlantModel, table: "pd.DataFrame", start: int = 0) -> dict:  # noqa: F821
    """Open-loop predictions of a model over a dataset, starting from the measured values at row ``start``."""
    choke = table["Choke_pct"].to_numpy(float)
    out = {}
    for key in OUTPUTS:
        ch = model[key]
        measured = table[key].to_numpy(float)
        pred = np.full(len(table), np.nan)
        pred[start:] = _simulate_channel([ch.a0, ch.a1, ch.a2, ch.tau, ch.theta], choke[start:], measured[start])
        out[key] = pred
    return out


def r_squared(measured: np.ndarray, predicted: np.ndarray) -> float:
    """Coefficient of determination of ``predicted`` against ``measured``."""
    residual = float(np.sum((measured - predicted) ** 2))
    total = float(np.sum((measured - measured.mean()) ** 2))
    return 1.0 - residual / total if total > 0 else float("nan")


@dataclass
class ChannelScore:
    """Accuracy of three predictors of one output channel on the test hours of a dataset."""

    channel: str
    tau_h: float
    gain_at_50: float
    r2_step_test_model: float
    r2_dataset_model: float
    r2_last_value: float
    rmse_step_test_model: float
    rmse_dataset_model: float
    rmse_last_value: float


def validate_models(table: "pd.DataFrame", fit_hours: int) -> tuple[list[ChannelScore], dict]:  # noqa: F821
    """Score the step-test model, a model fitted on the first ``fit_hours`` rows and the last value on the remaining rows.

    The last value holds the measurement of row ``fit_hours - 1`` constant, the simplest forecast of a free run.
    """
    if not 10 <= fit_hours <= len(table) - 10:
        raise ValueError(f"fit_hours must leave at least 10 rows on each side, so it lies between 10 and {len(table) - 10}, not {fit_hours}.")
    step = step_test_model()
    fitted = dataset_model(table, fit_hours)
    start = fit_hours - 1
    runs = {"step": free_run(step, table, start), "dataset": free_run(fitted, table, start)}
    scores = []
    test = slice(fit_hours, None)
    for key in OUTPUTS:
        measured = table[key].to_numpy(float)
        last = np.full(len(table) - fit_hours, measured[start])
        y = measured[test]
        rmse = lambda p: float(np.sqrt(np.mean((y - p) ** 2)))  # noqa: E731
        ch = fitted[key]
        scores.append(
            ChannelScore(
                channel=key.split("_")[0].replace("OilRate", "Q"),
                tau_h=float(ch.tau),
                gain_at_50=float(ch.a1 + 2 * ch.a2 * 50.0),
                r2_step_test_model=r_squared(y, runs["step"][key][test]),
                r2_dataset_model=r_squared(y, runs["dataset"][key][test]),
                r2_last_value=r_squared(y, last),
                rmse_step_test_model=rmse(runs["step"][key][test]),
                rmse_dataset_model=rmse(runs["dataset"][key][test]),
                rmse_last_value=rmse(last),
            )
        )
    return scores, runs


# -------------------------------------------------------------- closed loop
@dataclass
class Hour:
    """The true plant state after one control interval, with the decision that led to it."""

    hour: int
    target: float
    achievable: float
    choke: float
    Q: float
    WHP: float
    FLP: float
    BHP: float
    mode: str
    feasible_plans: int


def _record(k: int, sim: WellSimulator, target: float, achievable: float, mode: str, feasible: int) -> Hour:
    return Hour(k + 1, target, achievable, float(sim.u), float(sim.Q), float(sim.WHP), float(sim.FLP), float(sim.BHP), mode, feasible)


def run_mpc(scenario: Scenario, model: PlantModel, env: OperatingEnvelope, cfg: MPCConfig) -> Iterator[Hour]:
    """The MPC in closed loop on the simulator, as ``controller.run_closed_loop`` of the original."""
    sim = WellSimulator(u0=scenario.initial_choke, seed=scenario.seed)
    ctrl = ChokeMPC(model, env, cfg, u0=scenario.initial_choke)
    meas = dict(zip(OUTPUTS, sim.measure()))
    for k in range(scenario.hours):
        target = scenario.target(k)
        u_cmd = ctrl.compute(meas, target, choke_position=sim.u)
        meas = dict(zip(OUTPUTS, sim.step(u_cmd)))
        status = ctrl.log[-1]
        yield _record(k, sim, target, status.Q_target_achievable, status.mode, status.n_candidates_feasible)


def run_pi(scenario: Scenario, model: PlantModel) -> Iterator[Hour]:
    """The IMC-tuned PI rate loop of the original, which cannot see the pressure limits."""
    sim = WellSimulator(u0=scenario.initial_choke, seed=scenario.seed)
    ctrl = PIController(model, PIConfig(), u0=scenario.initial_choke)
    meas = dict(zip(OUTPUTS, sim.measure()))
    for k in range(scenario.hours):
        target = scenario.target(k)
        meas = dict(zip(OUTPUTS, sim.step(ctrl.compute(meas, target))))
        yield _record(k, sim, target, target, "PI", 0)


def run_operator(scenario: Scenario, model: PlantModel, env: OperatingEnvelope, du_max: float = 5.0) -> Iterator[Hour]:
    """The cautious operator of the original, who keeps a tenth of each pressure span away from its limits."""
    sim = WellSimulator(u0=scenario.initial_choke, seed=scenario.seed)
    u = sim.u
    for k in range(scenario.hours):
        target = scenario.target(k)
        u_set = operator_choke(model, env, target)
        u = u + float(np.clip(u_set - u, -du_max, du_max))
        sim.step(u)
        yield _record(k, sim, target, target, "OPERATOR", 0)


@dataclass
class Score:
    """Safety and production of one closed-loop run, audited on the true plant state."""

    controller: str
    violating_hours: int
    mean_rate_last30: float
    total_oil_bbl: float
    min_WHP: float
    min_FLP: float
    min_BHP: float
    worst_excursion_psi: float
    choke_travel_pct: float
    offset_last30: float


def score(controller: str, hours: list[Hour], env: OperatingEnvelope, initial_choke: float) -> Score:
    """Score a run as ``baselines.score`` of the original, with the worst excursion over all six limits."""
    violating = sum(1 for h in hours if env.violations(h.WHP, h.FLP, h.BHP))
    worst = 0.0
    for h in hours:
        worst = max(worst, env.WHP_min - h.WHP, h.WHP - env.WHP_max, env.FLP_min - h.FLP, h.FLP - env.FLP_max, env.BHP_min - h.BHP, h.BHP - env.BHP_max)
    tail = hours[-30:]
    travel = float(np.sum(np.abs(np.diff([initial_choke] + [h.choke for h in hours]))))
    return Score(
        controller=controller,
        violating_hours=violating,
        mean_rate_last30=float(np.mean([h.Q for h in tail])),
        total_oil_bbl=float(np.sum([h.Q for h in hours])),
        min_WHP=min(h.WHP for h in hours),
        min_FLP=min(h.FLP for h in hours),
        min_BHP=min(h.BHP for h in hours),
        worst_excursion_psi=max(worst, 0.0),
        choke_travel_pct=travel,
        offset_last30=float(np.mean([h.Q - h.achievable for h in tail])),
    )


def compare(scenario: Scenario, model: PlantModel, env: OperatingEnvelope, cfg: MPCConfig) -> Iterator[tuple[Hour, Hour, Hour]]:
    """The three controllers side by side, one hour at a time, on the same plant and the same noise."""
    return zip(run_mpc(scenario, model, env, cfg), run_pi(scenario, model), run_operator(scenario, model, env, cfg.du_max))


def seed_sweep(
    scenario: Scenario, seeds: list[int], model: PlantModel, env: OperatingEnvelope, cfg: MPCConfig
) -> Iterator[tuple[int, Score]]:
    """Scores of the three controllers for several noise seeds of one scenario."""
    for seed in seeds:
        case = Scenario(scenario.name, scenario.initial_choke, scenario.hours, seed, scenario.target_before, scenario.target_after, scenario.change_hour)
        runs = {"MPC": [], "PI": [], "Operator": []}
        for mpc, pi, op in compare(case, model, env, cfg):
            runs["MPC"].append(mpc)
            runs["PI"].append(pi)
            runs["Operator"].append(op)
        for name in CONTROLLERS:
            yield seed, score(name, runs[name], env, case.initial_choke)


# ------------------------------------------------------------ envelope and session
def envelope_summary(env: OperatingEnvelope, model: PlantModel, cfg: MPCConfig) -> dict:
    """The feasible choke window and the maximum safe rate of the simulator, and the same from the control model."""
    plant = max_safe_rate(env, strict=False)
    ctrl = ChokeMPC(model, env, cfg)
    seen = ctrl.ssto.envelope_limits()
    return {
        "plant": None if plant is None else {key: plant[key] for key in ("u", "Q", "WHP", "FLP", "BHP", "binding", "u_min_feasible", "u_max_feasible", "Q_min_feasible")},
        "controller": seen or None,
        "limits": {name: getattr(env, name) for name in LIMIT_NAMES},
        "backoff_psi": cfg.backoff,
    }


class Session:
    """A controller that keeps its state between control intervals, as on a real well."""

    def __init__(self, model: PlantModel, env: OperatingEnvelope, cfg: MPCConfig) -> None:
        self.model, self.env, self.cfg = model, env, cfg
        self.ctrl: ChokeMPC | None = None

    def decide(self, oil_rate: float, whp: float, flp: float, bhp: float, choke: float, target: float) -> tuple[float, float, str, int, str]:
        """The next choke command for one set of measurements, with the achievable rate, the mode, the feasible plans and the active limits."""
        for name, value, low, high in (("oil_rate", oil_rate, 0, 1000), ("whp", whp, 0, 5000), ("flp", flp, 0, 5000), ("bhp", bhp, 0, 10000), ("choke", choke, 0, 100), ("target", target, 0, 1000)):
            check_number(name, value, low, high)
        if self.ctrl is None:
            self.ctrl = ChokeMPC(self.model, self.env, self.cfg, u0=choke)
        meas = {Q_KEY: oil_rate, WHP_KEY: whp, FLP_KEY: flp, BHP_KEY: bhp}
        command = self.ctrl.compute(meas, target, choke_position=choke)
        status = self.ctrl.log[-1]
        achievable = status.Q_target_achievable
        return float(command), float(achievable), status.mode, int(status.n_candidates_feasible), ",".join(status.active_constraints)


def audit(rows: list[tuple[float, float, float]], env: OperatingEnvelope) -> dict:
    """Count the hours outside each limit in a logged series of WHP, FLP and BHP."""
    counts = {name: 0 for name in LIMIT_NAMES}
    violating = 0
    for whp, flp, bhp in rows:
        broken = env.violations(whp, flp, bhp)
        violating += bool(broken)
        for name in broken:
            counts[name] += 1
    return {"hours": len(rows), "violating_hours": violating, "by_limit": counts}


def custom_scenario(initial_choke: float, target_before: float, target_after: float, change_hour: int, hours: int, seed: int) -> Scenario:
    """A scenario from its parts, with checks."""
    check_number("initial_choke", initial_choke, 0.0, 100.0)
    check_number("target_before", target_before, 1.0, 500.0)
    check_number("target_after", target_after, 1.0, 500.0)
    check_number("hours", hours, 31, MAX_HOURS)
    check_number("change_hour", change_hour, 0, hours)
    check_number("seed", seed, 0, 2**31 - 1)
    return Scenario("custom", float(initial_choke), int(hours), int(seed), float(target_before), float(target_after), int(change_hour))


def scenario_of(name: str, seed: int = -1) -> Scenario:
    """A scenario of the original study, with its own seed or with ``seed`` when it is not negative."""
    if name not in SCENARIOS:
        raise ValueError(f"scenario must be one of {', '.join(SCENARIOS)} or 'custom', not {name!r}.")
    base = SCENARIOS[name]
    if seed < 0:
        return base
    check_number("seed", seed, 0, 2**31 - 1)
    return Scenario(base.name, base.initial_choke, base.hours, int(seed), base.target_before, base.target_after, base.change_hour)

