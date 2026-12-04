# Human Driving Habits and Human-Like Driving

[简体中文](README.zh-CN.md) · **English**

This research project studies how drivers develop individual habits across an entire trip and whether those habits can inform simulated driving. It covers pulling away, car following, braking, stopping, restarting, and lane keeping. The repository archives the R20 offline analysis, driver profiles, cross-trip evaluation, and experiments with CARLA and model predictive control (MPC).

**Start here** with the [English setup and verification steps](#setup-and-verification) below. The [full step-by-step guide](docs/usage.md) is available in Chinese.

## Project overview

Drivers adjust their following distance, acceleration, braking rhythm, and stopping behavior to traffic conditions. Choices also carry over from one phase of a trip to the next. The space a driver leaves behind a lead vehicle can affect when they need to brake, and moving off again depends in part on what the lead vehicle does. This project uses the whole trip as the unit of analysis to study how these behaviors connect and which individual differences recur on independent trips.

The offline pipeline builds traceable, versioned profiles from records with identified human-controlled driving intervals. Each profile records its source trips, behavior statistics, sample counts, and missing signals. New trips can produce a new profile version for comparison with earlier ones. Vehicle type and scenario are recorded so evaluations can use comparable conditions.

## What is in the repository

| Component | What the archived code provides |
| --- | --- |
| Data import and quality checks | Imports CSVs or a local trip index. Records data provenance, vehicle and trip identifiers, signal units, time gaps, invalid samples, and eligible human-controlled intervals. |
| Driving behavior analysis | Extracts speed, acceleration, deceleration, jerk, and following time headway wherever the required signals are available. Exports row-level features, quality reports, and summary statistics. |
| Driver profiles and version history | Aggregates modeling trips for the same driver. Supports JSON export and storage, inspection, and selection of profile versions in a local SQLite database. |
| Cross-trip evaluation | Holds out whole original trips and compares individual and pooled profiles with the held-out statistics. Reports improvement, degradation, or insufficient evidence for each metric. |
| Vehicle dynamics and simulation experiments | Includes low-speed engagement, braking-to-stop transitions, dynamics scoring, historical MPC replay, and CARLA entry points. Replication requires the matching simulator, models, and archives. |
| Runnable demonstrations | Provides synthetic trip fixtures, command-line examples, a local Streamlit interface, and automated tests. |

[Offline analysis and profiles](docs/offline.md) · [Whole-trip evaluation protocol](docs/evaluation.md) · [CARLA setup](docs/carla_setup.md)

## Research goals

1. **Learn driving behavior across a whole trip.** Study response and acceleration when pulling away, time headway and relative speed while following, deceleration and stopping time while braking, and observed lateral tracking and lane position. Evaluate how these behaviors connect during transitions such as slowing behind another vehicle, stopping, and moving off again.
2. **Test whether personal profiles carry over to new trips.** Use modeling trips to build each profile, freeze the profile, and evaluate it on complete trips held out from modeling. Compare individual and pooled profiles under comparable vehicle and scenario conditions, and report errors and sample coverage for each behavior.
3. **Test whether personalization improves simulated driving.** The planned closed-loop comparison holds vehicle configuration, route, starting conditions, and control constraints fixed. It compares a common policy, a policy using the target driver's profile, and a policy using another driver's profile. Planned outcomes include style similarity, trip completion, tracking error, stopping error, and collisions, reported by trip and by phase.

## Reproducible examples and recorded results

The figures retain the Chinese labels from the archive. English captions and the numerical results are provided below.

### 1. Driving signals from held-out trips

The first figure uses two synthetic held-out trips shipped in the repository. Each trip has 169 eligible samples from human-marked intervals, 163 of which meet the following-headway criteria. The plots preserve the original time axis and break at missing or invalid data. Headway is computed only when the lead vehicle is valid, the distance is positive, and ego speed exceeds the configured threshold. [Fixture index](fixtures/evaluation_sample/index.csv) · [Signal and missing-data rules](docs/offline.md)

![Speed and following time headway over time for two synthetic held-out trips. Gaps indicate intervals without valid observations.](docs/figures/synthetic-holdout-signals.png)

### 2. Individual and pooled profiles on unseen trips

Synthetic drivers A and B each contribute two modeling trips and one held-out trip. The comparison uses the absolute error of the median following time headway. For A, the individual profile has about 0.70 s of error and the pooled profile is close to 0 s. For B, the individual profile is close to 0 s and the pooled profile has about 0.70 s of error. The example demonstrates that the evaluation can report both improvement and degradation. Benefits for real driving remain unverified. [Evaluation protocol](docs/evaluation.md) · [Fixture design and coverage](docs/data_inventory.md)

![The individual profile has a larger headway error for synthetic driver A and a smaller error for synthetic driver B.](docs/figures/synthetic-headway-error.png)

### 3. R20 historical dynamics replay

The R20 Model 3 experiment report summarizes a replay of the frozen R18 baseline on two development trips. The model completed 263 of 280 planned rollout windows. Peak speed error in completed windows exceeded the 0.70 m/s threshold in all four groups. Both 3 s groups had completion rates below 95%. [R20 archive status](docs/status.md) · [Requirements for historical replication](docs/carla_setup.md)

![Across two development trips and two horizons, the peak speed errors of the R18 baseline exceed the 0.70 m/s threshold.](docs/figures/r20-historical-rollout-peaks.png)

| Development trip | Horizon | Completed / planned windows | Completion rate | Completed-window RMSE (m/s) | Completed-window peak error (m/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 01 | 1 s | 66 / 69 | 95.65% | 0.21079 | 1.66819 |
| 01 | 3 s | 57 / 65 | 87.69% | 0.37360 | 2.52734 |
| 02 | 1 s | 74 / 75 | 98.67% | 0.20503 | 1.70554 |
| 02 | 3 s | 66 / 71 | 92.96% | 0.30001 | 2.63068 |

In the R20 leave-one-trip-out analysis, the launch-engagement candidate both reduced target-frame speed error and increased balanced detection rate in **1 of 40** comparable folds. The braking-to-stop candidate met both conditions in **1 of 36** folds. Full replication requires the original experiment archives.

## Archive status

Development is paused. This repository is the **R20 source archive, version 0.6.0**. Model 3 dynamics development used 40 training trips and two development trips. No new candidate passed the criteria for freezing. Historical MPC replay covered 40 decisions at previously recorded starting points. Independent MPC acceptance testing and CARLA closed-loop trials were not run in R20. MPC took control for zero cycles. On-road performance remains unverified. [Detailed status](docs/status.md)

## Setup and verification

Use **Code → Download ZIP** on the GitHub repository page and extract the archive. Open PowerShell in the directory containing `app.py` and `requirements-lock.txt`. The project metadata declares Python 3.11 or later. The R20 lockfile was validated on Windows x64 with **CPython 3.13.15**.

```powershell
py -3.13 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements-lock.txt -e .
& $py -m pip check
```

Run both examples with the included synthetic fixtures.

```powershell
& $py -m drivedna_offline.cli --demo --output outputs/demo
& $py -m drivedna_offline.evaluation.cli --demo --output outputs/evaluation
```

- The first command reports **three trips and two drivers**. Each trip has 108 eligible samples out of 120 rows. Check `outputs/demo/profiles.json`, `quality_report.json`, `source_manifest.json`, and the feature CSVs.
- The evaluation reports **two held-out trips**. Open `report.md` and `split_manifest.json` in the experiment directory printed by the command. For drivers A and B, confirm that `trip_003` was held out and that the headway errors match the example above.

To open the local UI, run the following command and visit [localhost:8501](http://127.0.0.1:8501). The archived interface uses Chinese labels.

```powershell
& $py -m streamlit run app.py --server.address 127.0.0.1
```

1. Open **Experiment Reports (实验报告) → Demos and Tests (演示与测试) → Synthetic Data Demo (合成数据演示)**. Select `fixture_driver_a` to view data quality, curves, and the driver profile.
2. Use **Save Current Driver Profile (保存当前驾驶员画像)**, then open **Driver Profiles (驾驶画像) → Saved Profiles (已保存画像)** to verify the saved version. With the same SQLite path, the version is still available after a restart.
3. For browser-based evaluation, open **Experiment Reports (实验报告) → Simulation and Validation (仿真与验证) → Cross-Trip Profile Evaluation (跨行程画像验证)**. Select the synthetic evaluation fixture and click **Freeze Split and Evaluate (冻结划分并评估)**.

The following commands run the round-specific tests, the full test suite, and the local Streamlit smoke check. Run these from the repository root in a separate PowerShell session with `$py` set as above.

```powershell
& $py -m pytest -q tests/test_round18.py tests/test_round19.py tests/test_round20.py
& $py -m pytest -q
& $py scripts/smoke_streamlit.py
```

Some historical checks require external archives. Local outputs are written under `outputs/`, `reports/`, and `data/runtime/`. [Full usage guide](docs/usage.md) · [CSV import and SQLite documentation](docs/offline.md)

## Data and external resources

The CSVs in the repository are synthetic fixtures for checking sampling, segmentation, profiling, and reporting. For your own data, use the CSV upload or local index in **Driver Profiles (驾驶画像) → Import Driving Records (导入驾驶记录)**. Check the driver and trip identifiers, units, and control-mode flags before analysis. For an authorized copy of DriveDNA Sample, place the index and matching folder structure under `data/raw/drivedna_sample/`. [DriveDNA Sample dataset card](https://huggingface.co/datasets/HenryYHW/DriveDNA-Sample) · [Base fixtures](fixtures/drivedna_sample/README.md) · [Evaluation fixtures](fixtures/evaluation_sample/README.md)

The CARLA server, original recordings, frozen R18 model, R19 archives, and earlier training receipts are external resources. Simulation, historical replay, and Python 3.8.10 numerical verification have separate entry points. [CARLA 0.9.15 and archive requirements](docs/carla_setup.md)

## Terms of use

Copyright © 2026 wen. The project's original code is licensed under [PolyForm Noncommercial 1.0.0](LICENSE). You may reproduce, use, modify, and distribute the code under its terms. When distributing it, pass on the license terms and [copyright notice](NOTICE) as required. Contact wen for separate written permission for commercial uses outside the scope of the public license. [Commercial licensing inquiries](https://github.com/qqq143/human-driving-habits/issues/new)

The existing CC0-1.0 notice applies to the synthetic fixture data explicitly identified by that notice. External datasets, models, CARLA, and Python dependencies are governed by their respective terms. [Third-party and data notices](THIRD_PARTY_NOTICES.md)

## Citation

Please cite the work when using it in a paper, report, or other research output. [Citation metadata](CITATION.cff)

> wen. (2026). *Human Driving Habits and Human-Like Driving* (R20, version 0.6.0) [Computer software]. GitHub. https://github.com/qqq143/human-driving-habits
