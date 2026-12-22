# Scheduled distortion budget on CIFAR-10

This exploratory comparison reuses rounds 1-40 of the constant-budget adaptive
run. It changes the distortion budget at the two existing learning-rate cuts.
The thresholds were chosen after inspecting the seed-42 control. The branch
shares its first 40 rounds with that control and is not an independent seed.

| Rounds | Learning rate | Added distortion budget |
| --- | ---: | ---: |
| 1-40 (shared) | 0.03 | 0.031025135562920837 |
| 41-50 | 0.015 | 0.03085 |
| 51-60 | 0.0075 | 0.03084 |

Run the commands below from the repository root in the project environment
on Linux or WSL with Python 3.11. The source control directory defaults to
`outputs/block1024-60-dec15` and the branch to `outputs/block1024-timed-dec21`.
Both commands accept `--control PATH` and `--branch PATH`. Use separate paths.
Data, histories, model checkpoints and client residuals are local inputs.

## Check and resume

The control needs `protocol.json`, `adaptive.json`, `adaptive/config.json`,
`adaptive/round-40.pt` and `adaptive/residuals/40-{0,1,2,3}.pt`. Keep the
manifest path in the original configuration accessible. Training also needs
the corresponding CIFAR-10 data. The runner checks the seed, four clients,
1,024-element blocks, error feedback, 127 QSGD levels and 128-symbol window.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m experiments.scheduled_budget.run --check
```

This reads the source checkpoint and verifies any saved branch checkpoints,
including model hashes, client selections and residual energies. To train
rounds 41-60 or resume an interrupted branch, explicitly use

```bash
python -m experiments.scheduled_budget.run --run
```

The branch gets its own copy of the round-40 state. The runner also mirrors
JSON under `outputs/mirror/<branch name>`. Set `FL_MIRROR_ROOT` to change the
mirror root. When resuming, keep the same paths and protocol.

## Compare saved runs without training

The analysis needs Matplotlib and only reads JSON. Supply `protocol.json` in
each directory, `qsgd.json`, `p1.json` and `adaptive.json` in the control,
and `adaptive.json` plus the completed `result.json` in the branch.

```bash
python -m experiments.scheduled_budget.analyse --final --output outputs/budget-analysis
```

The `final/` subdirectory receives `rounds.csv`, `summary.csv`, `decisions.csv`
and two plots in PDF and PNG. The script checks the shared history, model
chain, budget choices and byte totals. Full-run totals count the shared
prefix once per method. The plots and decision comparison cover only the
new rounds. Omit `--final` to allow a `preview-rN/` report after round 41.
