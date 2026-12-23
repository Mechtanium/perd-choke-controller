# Autonomous choke control

This [PERD](https://perd.app) workflow sets the production choke of a naturally flowing oil well once an hour with constrained model predictive control (MPC). It adapts the [autonomous choke controller](https://github.com/rahulpaul-07/autonomous-choke-controller) of Rahul Paul, written for round 2 of the Honeywell Campus Connect hackathon and published under the MIT licence. The original README is in [docs/UPSTREAM_README.md](docs/UPSTREAM_README.md), and the original code, notebook, slides, results and tests keep their folders.

## Method

The plant is a simulator of one well in `src/simulator.py`. It solves a linear inflow relation, a tubing pressure loss, an orifice equation for the choke and a back-pressure curve for the flowline at each hour, and it adds first-order lags, measurement noise and a ramp limit of 5 % per hour on the choke. The original author calibrated its coefficients on the reference dataset in `data/`.

The controller never sees the physics of the simulator. A designed step test on the simulator gives data for a Hammerstein model of each output, a quadratic steady-state curve followed by a first-order lag.

$$y_{ss}(u) = a_0 + a_1 u + a_2 u^2, \qquad \tau \frac{dy}{dt} = y_{ss}(u) - y$$

where:

- $y$ is one output, the oil rate $Q$ or the wellhead, flowline or bottom-hole pressure (WHP, FLP, BHP)
- $u$ is the choke opening in percent
- $a_0$, $a_1$ and $a_2$ are the fitted coefficients of the steady-state curve
- $\tau$ is the fitted time constant in hours

The controller has two layers. A steady-state target optimiser scans the choke range on the model curves, keeps the openings whose steady state stays 5 psi inside all six pressure limits, and picks the rate closest to the requested target. A target beyond reach becomes the highest safe rate, and the controller reports the mode CONSTRAINED. The dynamic layer then rolls 451 candidate two-move plans forward over 40 hours, rejects any plan whose forecast leaves the limits, and applies the first move of the cheapest survivor. A disturbance estimator removes the steady-state offset.

## Operations

| Operation | Purpose | Answers |
| --- | --- | --- |
| `simulate` | Runs the MPC, a PI benchmark and an operator benchmark on the simulator, hour by hour | A stream of hourly states and three scores |
| `seeds` | Repeats one scenario over several noise seeds | A stream of scores, three per seed |
| `identify` | Scores the control models on the test hours of the reference dataset or of an uploaded table | A stream of channel scores and hourly predictions |
| `envelope` | Reports the feasible choke window, the maximum safe rate and the binding limit | JSON text |
| `decide` | Runs the controller on a live stream of measurements, one item per hour | A stream of choke commands, achievable rates and modes |
| `audit` | Counts the hours outside the limits in a logged series of pressures | JSON text |

The page runs the first four operations. `decide` and `audit` serve other programs, for example a historian that sends measurements each hour.

## Scenarios

| Scenario | Start | Target | Hours |
| --- | --- | --- | --- |
| A, start-up | 18 % choke | 100 bbl/hr | 90 |
| B, target change | 32 % choke | 100, then 150 bbl/hr from hour 40 | 140 |
| C, infeasible target | 40 % choke | 120, then 200 bbl/hr from hour 30 | 140 |
| Recovery | 10 % choke, outside the envelope | 100 bbl/hr | 90 |

A custom scenario takes its own start, two targets, the hour of the change and the length of the run.

## Input data

The closed-loop operations need no data, because the simulator generates the well. `identify` uses the bundled reference dataset, 120 hourly rows at five choke levels between 30 % and 65 %. An uploaded table needs at least 20 hourly rows with these columns.

| Column | Content |
| --- | --- |
| `Choke_pct` | Choke opening, in percent |
| `OilRate_bbl_hr` | Oil rate, in bbl/hr |
| `WHP_psi` | Wellhead pressure, in psi |
| `FLP_psi` | Flowline pressure, in psi |
| `BHP_psi` | Bottom-hole pressure, in psi |

## Results

The workflow reproduces the published results of the original study to the second decimal. All numbers below come from the simulator with the default limits.

| Scenario C, target 200 bbl/hr | Hours outside limits | Rate, last 30 h, bbl/hr | Worst excursion, psi |
| --- | --- | --- | --- |
| MPC, published | 0 of 140 | 164.9 | 0 |
| MPC, reproduced | 0 of 140 | 164.89 | 0 |
| MPC, seeds 101 to 110 (new) | 0 in all 10 runs | 164.70 to 165.02 | 0 |
| MPC, seeds 1 to 10 | 0 in all 10 runs | 164.57 to 165.16 | 0 |
| Operator benchmark | 0 | 156.10 | 0 |
| PI benchmark, seeds 101 to 110 | 96 to 97 of 140 | 199.88 to 200.02 | up to 146.6 |

The maximum safe rate of the simulator is 166.2 bbl/hr at a 70.65 % choke, where the BHP minimum binds. The MPC therefore produces 99.2 % of the ceiling and 5.6 % more oil than the cautious operator, without a violation. The PI loop meets the target only by drawing the bottom-hole pressure 146 psi below its limit.

The benchmarks are as good as the MPC when the target is reachable. In Scenarios A and B the PI loop and the operator also stay inside the limits and settle within 0.5 bbl/hr of the target, and the operator moves the choke less than the MPC. The advantage of the MPC appears only when a limit binds.

### Control model on held-out hours

The `identify` operation fits a model on the first 70 hours of the reference dataset (choke levels 30 %, 40 % and 55 %) and runs three predictors open loop over the last 50 hours (45 % and 65 %).

| Output | R², step-test model | R², dataset model | R², last value |
| --- | --- | --- | --- |
| Oil rate | 0.981 | 0.992 | -0.01 |
| WHP | 0.971 | 0.876 | 0.00 |
| FLP | 0.983 | 0.942 | 0.00 |
| BHP | 0.974 | 0.512 | -0.03 |

The original study reports R² of 0.983 to 0.993 for the step-test model on the whole dataset, and the workflow reproduces these values. The step-test model is not a fully independent check, because the simulator behind the step test was calibrated on the same dataset. The dataset model is an honest held-out test, and its BHP prediction is weak, because the 65 % choke of the test hours lies outside the fit range. The option **Reference dataset** on the page runs the MPC with a model identified from all 120 hours, and the MPC still keeps Scenario C inside the limits at 164.6 to 164.9 bbl/hr over twenty seeds.

## Differences from the original

- **Interface.** The Streamlit demo and the FastAPI service of the original become PERD operations and a perdlit page. Their files stay in `app/` and `service/`.
- **New seeds.** The original tuned the controller on Scenario C with seed 3 and swept seeds 1 to 10. The seed sweep of the workflow defaults to seeds 101 to 110.
- **Held-out model check.** The fit of a model on the first hours of the dataset and its test on the rest are new.
- **Dependencies.** The workflow needs numpy, scipy and pandas. The original study also needs matplotlib for its figures.

## Limits

- The plant is a simulator, not a real well. All closed-loop results hold for the simulator and its calibration.
- The six pressure limits are placeholders chosen by the original author, because the hackathon brief gave none. They bracket the pressures in the reference dataset, and the sidebar changes them.
- The simulator extrapolates beyond the choke range of the dataset, 30 % to 65 %. The maximum safe rate sits at 70.65 %.
- The original study reports that model errors beyond its tested range, a BHP time constant under-estimated by more than about 30 %, can cause small violations. Its Monte-Carlo study is in `src/robustness.py`.

## Data and licence

The code is under the MIT licence of the original, copyright Rahul Paul, in [LICENSE](LICENSE). The reference dataset in `data/` and the slides in the repository root come from the Honeywell Campus Connect hackathon, and no separate terms are given for them. The owner of this workflow decided to keep the dataset and the slides and to use the dataset in the workflow. Ask the original author or the organisers before reusing the dataset elsewhere.

## Tests

`python -m pytest tests` runs the PERD checks, the tests of the method and of the operations, and five test files of the original. Three files of the original run as scripts, as `python tests/test_spec_compliance.py`, and two of them need the packages in `docs/UPSTREAM_requirements.txt`.
