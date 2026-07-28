# 6G Network Slicing PPO Simulator

This repository contains a publishable project structure for a heterogeneous 6G network slicing simulator and a PPO-ready Gymnasium environment.

## What changed from the original Colab cells

- The notebook cells were converted into a reusable Python package under `src/slicesim`.
- The simulator now uses a validated YAML scenario file instead of hard-coded Google Drive paths.
- The RL action space controls the core slicing decision: per-slice bandwidth ratios for each base-station type (`macro`, `micro`, `pico`).
- The PPO state and reward use real metrics from the simulator: connection ratio, usage, coverage, blocking, handover, SLA violation, overload, instability, and efficiency.
- Training, evaluation callbacks, checkpoints, hyperparameter logging, and final model saving are available through `slicesim-train`.

## Project layout

```text
configs/ex_input.yml        # 6G scenario and baseline static ratios
src/slicesim/config.py      # YAML loading and validation
src/slicesim/core.py        # BaseStation, NetworkSlice, Client, Coverage models
src/slicesim/simulation.py  # simulation builder and metrics collection
src/slicesim/rl_env.py      # Gymnasium environment for PPO
src/slicesim/train_ppo.py   # training entry point
tests/                      # fast smoke tests
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Or, if you do not want editable installation:

```bash
pip install -r requirements.txt
```

## Run a simulation

```bash
slicesim configs/ex_input.yml
```

The metrics CSV path is controlled by `settings.metrics_file` in the YAML file.

## Train PPO

For a quick local smoke run:

```bash
slicesim-train --config configs/ex_input.yml --output-dir results --timesteps 1000 --lightweight
```

For a laptop run with the full scenario, remove `--lightweight` and increase timesteps:

```bash
slicesim-train --config configs/ex_input.yml --output-dir results --timesteps 50000
```

You can change output paths in the YAML or through the CLI arguments after copying the project to your laptop.

## Research notes

The baseline ratios in `configs/ex_input.yml` are kept as a static slicing baseline. PPO learns dynamic slicing profiles by converting each action group with softmax, guaranteeing that every base-station type has valid slice ratios that sum to 1. This makes the experiment directly aligned with dynamic network slicing rather than changing exogenous demand.
