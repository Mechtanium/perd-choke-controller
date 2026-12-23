"""Tests of the method module, including the reproduction of the published results."""

import math

import pytest

import choke_control as c


@pytest.fixture(scope="module")
def model():
    return c.step_test_model()


def runs_of(case, model, env=None, cfg=None):
    env, cfg = env or c.envelope_of(), cfg or c.config_of()
    runs = {name: [] for name in c.CONTROLLERS}
    for hours in c.compare(case, model, env, cfg):
        for name, hour in zip(c.CONTROLLERS, hours):
            runs[name].append(hour)
    return {name: c.score(name, runs[name], env, case.initial_choke) for name in c.CONTROLLERS}


def test_scenario_c_reproduces_the_published_comparison(model):
    scores = runs_of(c.SCENARIOS["C"], model)
    assert scores["MPC"].violating_hours == 0
    assert scores["MPC"].mean_rate_last30 == pytest.approx(164.89, abs=0.01)
    assert scores["Operator"].mean_rate_last30 == pytest.approx(156.10, abs=0.01)
    assert scores["PI"].violating_hours == 97
    assert scores["PI"].worst_excursion_psi == pytest.approx(145.7, abs=0.1)
    assert scores["MPC"].choke_travel_pct == pytest.approx(40.75)


@pytest.mark.parametrize("name, rate", [("A", 100.23), ("B", 150.17)])
def test_reachable_targets_are_tracked_without_violations(model, name, rate):
    scores = runs_of(c.SCENARIOS[name], model)
    assert scores["MPC"].violating_hours == 0
    assert scores["MPC"].mean_rate_last30 == pytest.approx(rate, abs=0.01)


def test_new_seeds_keep_the_mpc_inside_the_envelope(model):
    results = list(c.seed_sweep(c.SCENARIOS["C"], [101, 102, 103], model, c.envelope_of(), c.config_of()))
    mpc = [s for _, s in results if s.controller == "MPC"]
    assert len(mpc) == 3 and all(s.violating_hours == 0 for s in mpc)
    assert all(164.0 < s.mean_rate_last30 < 166.2 for s in mpc)
    assert all(s.violating_hours > 50 for _, s in results if s.controller == "PI")


def test_the_envelope_matches_the_published_ceiling(model):
    summary = c.envelope_summary(c.envelope_of(), model, c.config_of())
    assert summary["plant"]["Q"] == pytest.approx(166.2, abs=0.05)
    assert summary["plant"]["binding"] == "BHP_min"
    assert summary["plant"]["u_min_feasible"] == pytest.approx(15.5)
    assert summary["plant"]["u_max_feasible"] == pytest.approx(70.65)
    assert summary["controller"]["Q_max"] < summary["plant"]["Q"]


def test_a_tighter_bhp_limit_lowers_the_ceiling(model):
    summary = c.envelope_summary(c.envelope_of({"BHP_min": 2950.0}), model, c.config_of())
    assert summary["plant"]["Q"] == pytest.approx(143.0, abs=0.1)


def test_the_step_test_model_reproduces_the_published_fit(model):
    from identification import cross_validate

    val = cross_validate(model, c.read_dataset())
    assert val.loc["Q", "R2"] == pytest.approx(0.989, abs=0.001)
    assert val.loc["WHP", "R2"] == pytest.approx(0.983, abs=0.001)
    assert val.loc["FLP", "R2"] == pytest.approx(0.993, abs=0.001)
    assert val.loc["BHP", "R2"] == pytest.approx(0.989, abs=0.001)


def test_held_out_hours_beat_the_last_value():
    scores, runs = c.validate_models(c.read_dataset(), 70)
    assert [s.channel for s in scores] == ["Q", "WHP", "FLP", "BHP"]
    for s in scores:
        assert s.r2_step_test_model > 0.95
        assert s.rmse_step_test_model < s.rmse_last_value
        assert s.rmse_dataset_model < s.rmse_last_value
    assert math.isnan(runs["step"]["BHP_psi"][0]) and not math.isnan(runs["step"]["BHP_psi"][69])


def test_a_session_decides_like_the_closed_loop(model):
    from simulator import WellSimulator

    case = c.SCENARIOS["C"]
    expected = [h.choke for h in c.run_mpc(case, model, c.envelope_of(), c.config_of())][:20]
    sim = WellSimulator(u0=case.initial_choke, seed=case.seed)
    session = c.Session(model, c.envelope_of(), c.config_of())
    meas = sim.measure()
    seen = []
    for k in range(20):
        command, *_ = session.decide(*meas, sim.u, case.target(k))
        meas = sim.step(command)
        seen.append(sim.u)
    assert seen == pytest.approx(expected)


def test_audit_counts_each_limit():
    result = c.audit([(250.0, 180.0, 3000.0), (150.0, 220.0, 2800.0)], c.envelope_of())
    assert result["violating_hours"] == 1
    assert result["by_limit"] == {"WHP_min": 1, "WHP_max": 0, "FLP_min": 0, "FLP_max": 1, "BHP_min": 1, "BHP_max": 0}


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda: c.envelope_of({"BHP_min": 3400.0}), "BHP_max must be above"),
        (lambda: c.envelope_of({"WHP_max": float("nan")}), "WHP_max"),
        (lambda: c.config_of(horizon=1), "horizon"),
        (lambda: c.custom_scenario(40, 100, 120, 10, 20, 1), "hours"),
        (lambda: c.scenario_of("D"), "scenario"),
        (lambda: c.read_dataset("a,b\n1,2"), "no column"),
        (lambda: c.validate_models(c.read_dataset(), 115), "fit_hours"),
        (lambda: c.model_of("pickle"), "model_source"),
    ],
)
def test_bad_arguments_are_refused(call, message):
    with pytest.raises(ValueError, match=message):
        call()
