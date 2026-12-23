"""The page of the autonomous choke control workflow, with the scenario and the settings on the left.

The Closed loop tab runs ``simulate`` and sets the MPC beside a PI rate loop and a cautious operator. The Seeds tab runs ``seeds`` over noise seeds that the original study never used. The Model tab runs ``identify`` on the reference dataset, and the Envelope tab runs ``envelope``.
"""

import json

import perdlit as pl

from workflow import envelope, identify, seeds, simulate

SCENARIOS = {
    "C": "C. Infeasible target, 120 then 200 bbl/hr",
    "B": "B. Target change, 100 then 150 bbl/hr",
    "A": "A. Start-up from an 18 % choke to 100 bbl/hr",
    "RECOVERY": "Recovery from a 10 % choke, outside the envelope",
    "custom": "Custom scenario",
}
LIMITS = [
    ("whp_min", "WHP minimum (psi)", 200.0),
    ("whp_max", "WHP maximum (psi)", 320.0),
    ("flp_min", "FLP minimum (psi)", 140.0),
    ("flp_max", "FLP maximum (psi)", 210.0),
    ("bhp_min", "BHP minimum (psi)", 2850.0),
    ("bhp_max", "BHP maximum (psi)", 3300.0),
]


def run_line(run: pl.Run, idle: str) -> None:
    """The state of a run in words."""
    if run.state == "running":
        pl.caption("Running. The charts fill in as the answers arrive.")
    elif run.state == "error":
        pl.markdown(f"**The run failed.** `{run.error}`")
    elif run.state == "done" and run.started_at and run.finished_at:
        pl.caption(f"Finished in {run.finished_at - run.started_at:.1f} s.")
    elif run.state == "detached":
        pl.caption("The page restarted during this run. Run it again for its results.")
    else:
        pl.caption(idle)


# --------------------------------------------------------------------- sidebar
with pl.sidebar:
    pl.header("Scenario")
    labels = list(SCENARIOS.values())
    chosen = pl.selectbox("Scenario", labels, key="scenario")
    scenario = next(name for name, label in SCENARIOS.items() if label == chosen)
    custom = {"initial_choke": 40.0, "target_before": 120.0, "target_after": 200.0, "change_hour": 30, "hours": 140}
    if scenario == "custom":
        custom = {
            "initial_choke": pl.number_input("Initial choke (%)", 0.0, 100.0, 40.0, 1.0, key="initial_choke"),
            "target_before": pl.number_input("First target (bbl/hr)", 1.0, 500.0, 120.0, 5.0, key="target_before"),
            "target_after": pl.number_input("Second target (bbl/hr)", 1.0, 500.0, 200.0, 5.0, key="target_after"),
            "change_hour": pl.number_input("Hour of the target change", 0, 2000, 30, 1, key="change_hour"),
            "hours": pl.number_input("Hours to simulate", 31, 2000, 140, 10, key="hours"),
        }
    seed = pl.number_input(
        "Noise seed", -1, 2**31 - 1, -1, 1, key="seed", help="Minus one keeps the seed of the original study for the scenario."
    )
    model_label = pl.radio(
        "Control model",
        ["Step test on the simulator (original)", "Reference dataset"],
        key="model_source",
        help="The model inside the MPC and the benchmarks. The plant is always the simulator.",
    )
    model_source = "step_test" if model_label.startswith("Step") else "dataset"

    pl.header("Controller")
    horizon = pl.number_input("Prediction horizon (h)", 2, 200, 40, 1, key="horizon")
    move_weight = pl.number_input("Move suppression weight", 0.0, 10000.0, 15.0, 1.0, key="move_weight")
    backoff = pl.number_input(
        "Constraint back-off (psi)", 0.0, 100.0, 5.0, 0.5, key="backoff", help="The controller keeps this margin inside each limit."
    )
    with pl.expander("Operating limits"):
        limits = {name: pl.number_input(label, 0.0, 10000.0, value, 5.0, key=name) for name, label, value in LIMITS}
        pl.caption("The original author chose these limits, because the hackathon brief gave none.")

settings = {"horizon": horizon, "move_weight": move_weight, "backoff": backoff, "model_source": model_source, **limits}

# ------------------------------------------------------------------------ page
pl.title("Autonomous choke control")
pl.markdown(
    "A two-layer model predictive controller sets the **production choke** of a naturally flowing oil well once an hour. "
    "A steady-state optimiser picks the highest safe rate up to the target, and a dynamic layer rejects any plan whose "
    "40-hour forecast leaves the pressure limits on WHP, FLP or BHP. The plant is a simulator calibrated on a hackathon dataset."
)

loop_tab, seeds_tab, model_tab, envelope_tab = pl.tabs(["Closed loop", "Seeds", "Model", "Envelope"], key="tabs")

with loop_tab:
    run = pl.button(
        "Simulate",
        callable=simulate,
        kwargs={"scenario": scenario, "seed": seed, **custom, **settings},
        key="simulate",
    )
    run_line(run, "A run of 140 hours takes about one second, plus a few seconds for the first identification of the model.")

    mpc = [(0, "score"), (13, "MPC")]
    pi = [(0, "score"), (13, "PI")]
    operator = [(0, "score"), (13, "Operator")]
    columns = pl.columns(4)
    columns[0].metric("MPC rate, last 30 h (bbl/hr)", run, field=2, fmt=".1f", where=mpc)
    columns[1].metric("Operator rate, last 30 h (bbl/hr)", run, field=2, fmt=".1f", where=operator)
    columns[2].metric("MPC hours outside limits", run, field=1, fmt=".0f", where=mpc)
    columns[3].metric("PI hours outside limits", run, field=1, fmt=".0f", where=pi)
    pl.caption(
        "The benchmarks share the plant, the noise and the ramp limit. The PI loop chases the rate and cannot see the pressures. "
        "The operator holds the smallest choke that meets the target while keeping a tenth of each pressure span from its limits."
    )

    pl.subheader("Oil rate")
    pl.line_chart(
        run,
        x=1,
        y=[2, 3, 5, 9, 11],
        where=(0, "hour"),
        labels=["Hour", "Oil rate (bbl/hr)"],
        legend=["Target", "Achievable", "MPC", "PI", "Operator"],
        key="rate",
    )
    pl.subheader("Bottom-hole pressure")
    pl.line_chart(
        run,
        x=1,
        y=[8, 10, 12],
        where=(0, "hour"),
        labels=["Hour", "BHP (psi)"],
        legend=["MPC", "PI", "Operator"],
        key="bhp",
    )
    pl.caption(f"The BHP minimum is {limits['bhp_min']:.0f} psi. Readings below it mean a drawdown beyond the limit.")
    pl.subheader("MPC choke and wellhead pressure")
    left, right = pl.columns(2)
    with left:
        pl.line_chart(run, x=1, y=[4], where=(0, "hour"), labels=["Hour", "Choke (%)"], legend=["Choke"], height=220, key="choke")
    with right:
        pl.line_chart(
            run, x=1, y=[6, 7], where=(0, "hour"), labels=["Hour", "Pressure (psi)"], legend=["WHP", "FLP"], height=220, key="whp"
        )
    pl.subheader("Scores")
    pl.feed(
        run,
        fields=[13, 1, 2, 3, 6, 7, 8],
        labels=["Controller", "Hours outside limits", "Rate, last 30 h", "Total oil (bbl)", "Min BHP (psi)", "Worst excursion (psi)", "Choke travel (%)"],
        where=(0, "score"),
        height=170,
        key="scores",
        empty="The scores appear at the end of the run.",
    )
    pl.feed(
        run,
        fields=[1, 2, 3, 5, 13],
        labels=["Hour", "Target", "Achievable", "MPC rate", "Mode"],
        where=(0, "hour"),
        newest_first=True,
        height=200,
        key="modes",
        empty="The controller modes appear during the run.",
    )

with seeds_tab:
    pl.markdown(
        "The original study tuned the controller on Scenario C with seed 3. This tab repeats the chosen scenario over noise seeds "
        "that played no part in the tuning, and scores the MPC and both benchmarks on each."
    )
    a, b = pl.columns(2)
    first_seed = a.number_input("First seed", 0, 2**31 - 1000, 101, 1, key="first_seed")
    count = b.number_input("Seeds", 1, 200, 10, 1, key="count")
    swept = pl.button(
        "Run the seeds",
        callable=seeds,
        kwargs={"scenario": scenario, "first_seed": first_seed, "count": count, **custom, **settings},
        key="seeds",
    )
    run_line(swept, "Ten seeds take about five seconds.")
    pl.progress(swept, total=count, field=11, where=[(0, "score"), (12, "Operator")], key="seed_progress")
    pl.line_chart(
        swept,
        x=1,
        y=[2],
        where=[(0, "score"), (12, "MPC")],
        labels=["Seed", "MPC rate, last 30 h (bbl/hr)"],
        legend=["MPC"],
        height=220,
        key="seed_rate",
    )
    pl.feed(
        swept,
        fields=[1, 12, 10, 2, 6, 7],
        labels=["Seed", "Controller", "Hours outside limits", "Rate, last 30 h", "Min BHP (psi)", "Worst excursion (psi)"],
        where=(0, "score"),
        height=300,
        key="seed_scores",
    )

with model_tab:
    pl.markdown(
        "The controller predicts with a Hammerstein model, a quadratic steady-state curve and a first-order lag for each output. "
        "This tab fits such a model to the first hours of the reference dataset and runs three predictors open loop over the rest. "
        "The step-test model of the original study comes from the simulator, which the original author calibrated on this same dataset, "
        "so its score is not fully independent. The last value is the simple benchmark."
    )
    fit_hours = pl.number_input("Fit hours", 10, 110, 70, 5, key="fit_hours", help="The dataset has 120 hourly rows. The rest are test hours.")
    fitted = pl.button("Score the models", callable=identify, kwargs={"table": "", "fit_hours": fit_hours}, key="identify")
    run_line(fitted, "Scoring takes about five seconds.")
    pl.feed(
        fitted,
        fields=[10, 4, 5, 6, 7, 8, 9],
        labels=["Output", "R² step-test model", "R² dataset model", "R² last value", "RMSE step-test", "RMSE dataset", "RMSE last value"],
        where=(0, "channel"),
        height=180,
        key="channels",
        empty="The scores of the four outputs appear here.",
    )
    pl.line_chart(
        fitted,
        x=1,
        y=[3, 4, 5],
        where=(0, "hour"),
        labels=["Hour", "Oil rate (bbl/hr)"],
        legend=["Measured", "Step-test model", "Dataset model"],
        x_marks=[(fit_hours, "test hours")],
        key="model_q",
    )
    pl.line_chart(
        fitted,
        x=1,
        y=[6, 7, 8],
        where=(0, "hour"),
        labels=["Hour", "BHP (psi)"],
        legend=["Measured", "Step-test model", "Dataset model"],
        x_marks=[(fit_hours, "test hours")],
        key="model_bhp",
    )

with envelope_tab:
    pl.markdown("The feasible choke window and the maximum safe rate for the limits in the sidebar, from the simulator and from the control model.")
    found = pl.button("Compute the envelope", callable=envelope, kwargs={k: settings[k] for k in ("backoff", "model_source", *limits)}, key="envelope")
    run_line(found, "The envelope takes under a second.")
    if found.state == "done" and found.outputs:
        result = json.loads(found.last)
        plant, seen = result["plant"], result["controller"]
        if plant is None:
            pl.markdown("**No choke opening satisfies all six limits.** Widen the limits in the sidebar.")
        else:
            a, b, c = pl.columns(3)
            a.metric("Maximum safe rate (bbl/hr)", round(plant["Q"], 1))
            b.metric("Choke at that rate (%)", round(plant["u"], 2))
            c.metric("Binding limit", plant["binding"])
            pl.caption(f"Feasible choke window from {plant['u_min_feasible']:.2f} % to {plant['u_max_feasible']:.2f} %.")
        if seen:
            pl.caption(f"After the back-off of {result['backoff_psi']:g} psi the control model allows up to {seen['Q_max']:.1f} bbl/hr at a {seen['u_at_Qmax']:.2f} % choke.")
        pl.json(result)

pl.caption(
    "Adapted from the autonomous choke controller of Rahul Paul, under the MIT licence. The reference dataset comes from a "
    "Honeywell Campus Connect hackathon brief, and no separate terms are given for it."
)
