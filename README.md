# LIFT-IST: lifecycle-integrated in-system test framework

An independent research implementation inspired by Meta's [CP-Bench](https://github.com/facebookincubator/CP-Bench) configurable operator tests, deterministic inputs and diagnostic reporting. No upstream source code copied. LIFT extends the concept with a functional-to-structural escalation interface and a separate lifecycle test-contract / scheduling simulator.

## Quick start

Python 3.10+; install a PyTorch build appropriate for your platform (CPU or CUDA).
```bash
pip install -r requirements.txt
python run_benchmarks.py --list-ops
python run_benchmarks.py --preset quick --devices cpu
python run_benchmarks.py --preset standard --devices all-cuda
python run_benchmarks.py --devices cpu --ops matmul --inject cpu,matmul --backend mock
python -m unittest discover -s tests -v
python -m unittest test_lift -v
python lift.py
```
Injected mismatch deliberately returns exit status 1. JSON reports include each operator, device, error, runtime and modeled diagnostic requests. The duration limit is checked between probes, not a hard timeout.

## Architecture
Functional probes -> CPU float64 numerical comparison -> mismatch / error -> candidate fault domain -> structural test request -> mock backend. A real backend would need authenticated device-specific firmware, quiescence, isolation, approved pattern IDs, clocks, power and recovery checks. No real scan, ATPG, MBIST, IJTAG or SSN execution is implemented. Domain mapping is a diagnostic hypothesis, not physical localization.

The existing lift.py independently models contract dependencies, ECO invalidation and risk/deadline scheduling. Its results are synthetic, not tied to physical fault coverage. The RTL controller is a reference handshake, not integrated with the Python runner.

## Scope and limitations
Six initial functional probes: GEMM, attention, normalization, memory copy, elementwise, pipeline. CPU reference tolerances can yield false positives/negatives and require platform-specific calibration. GPU results are not automatically comparable across software versions. Memory copy does not establish HBM address coverage. Runtime is single-probe latency, not a calibrated performance regression detector. No distributed or concurrent workload mode yet. No production silicon access, no measured SDC detection rates, no verified novelty. See RESEARCH.md for the simulation assumptions.
