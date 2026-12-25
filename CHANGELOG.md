# Changelog

## 0.2.0

- The workflow is built with perd-worker 0.10, so its worker and its page have read-only files, `/tmp` in memory and 50 MiB of scratch disk each.
- The operations, the page and all answers are unchanged.

## 0.1.0

- First version as a PERD workflow, built on the autonomous choke controller of Rahul Paul.
- Six operations serve the simulator, the controller, the two benchmarks, a seed sweep, the model checks and a live controller session.
- The seed sweep defaults to noise seeds 101 to 110, which played no part in the tuning of the original study.
- A new check fits the control model on the first hours of the reference dataset and scores it, the step-test model and the last value on the remaining hours.
- The original README and requirements moved to the folder `docs/`.
