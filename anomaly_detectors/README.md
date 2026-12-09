# anomaly_detectors

This folder has the two detectors of the study, their training, and every update configuration. It also has the runner that replays a configuration over the recorded telemetry, with and without an injected fault.

It reads the outputs of `preprocessing/` and writes to `results/anomaly_detectors/` (trained models) and `results/configurations/` (replays).

## Layout

| Path | What it holds |
|---|---|
| `base_model.py` | Code shared by both detectors: scaling, training loop, scoring, test-time update, save and load |
| `mlp_ae/model.py`, `gru/model.py` | The MLP autoencoder and the GRU forecaster, each with its per-dataset settings |
| `train.py` | Trains one detector on a dataset's reference period |
| `data/` | Dataset definitions and result paths (`datasets.py`), window checks and the reference training draw (`windows.py`) |
| `configurations/policy.py` | The `Policy` interface every configuration follows, and the frozen configuration |
| `configurations/linear_adapter.py` | Local, shared and rate-matched adapter updates |
| `configurations/screened.py` | Any configuration behind the sensor check |
| `configurations/stream_replay.py` | The hour-by-hour replay, the ledger it writes, paired scoring and learning from the original recordings |
| `configurations/run_replay.py` | The configuration registry and the command that runs replays |
| `configurations/thresholds.py` | Trailing q0.99 thresholds |
| `configurations/selective/` | CANDI, M2N2, MemStream and Le et al. |
| `configurations/periodic/` | Monthly and drift-triggered retraining, and the M100 event chains |
| `configurations/levels/` | Calibrated frozen and the adaptive levels of local and shared adaptation |

## How a replay works

1. `run_replay.prepare_case` loads the record's placements, registers the fault on those nodes (`preprocessing/injection/overlay.py`) and restores the trained detector.
2. `stream_replay.replay` walks the stream in one-hour blocks. Each block's valid windows are scored under the current model before anything is learned from them.
3. The policy picks which windows may update the model (`select`) and applies one update (`learn`). Every policy and wrapper has the same methods, `pre_block`, `score`, `step`, `select` and `learn`, so the replay loop treats them all alike.
4. Wrappers add behaviour around a policy. `ScreenedPolicy` keeps windows flagged by the sensor check out of the update, `LearnFromOriginal` learns from the original recordings, and `PairedScoring` scores the unmodified window paired with each window with an added fault, under the same model and threshold.
5. The ledger records every scored window. Thresholds are applied to the saved scores afterwards by the reads in `evaluation/`.

## Entry points

| Command | Does |
|---|---|
| `python -m anomaly_detectors.train --detector mlp_ae --dataset cpu-partition --seed 0` | Train one detector (`run_detectors.slurm` trains them all) |
| `python -m anomaly_detectors.configurations.selective.m2n2 --dataset cpu-partition` | Per-row MLP-AE thresholds that M2N2 needs (`run_detectors.slurm` writes them after training) |
| `python -m anomaly_detectors.configurations.selective.fit_own_detectors --method le --dataset cpu-partition` | Fit the detectors that Le et al. and MemStream bring with them |
| `python -m anomaly_detectors.configurations.run_replay --dataset cpu-partition --detector mlp_ae --record zen4.json --configurations node_local --families heat7d:9` | Replay configurations on one placement record. Add `--smoke` for a 3-day test on 2 nodes |
| `python -m anomaly_detectors.configurations.periodic.monthly ...` | Monthly retraining under injected faults |
| `python -m anomaly_detectors.configurations.periodic.events ...` | M100 monthly retraining over the whole release, for the availability events |
| `python -m anomaly_detectors.configurations.levels.score_streams ...` | Frozen scores of every node, the input of the level models |
| `python -m anomaly_detectors.configurations.levels.calibrated_frozen --stage features\|fit\|levels ...` | Calibrated frozen thresholds |
| `python -m anomaly_detectors.configurations.levels.adaptive_levels ...` | Adaptive thresholds of local and shared adaptation |

## Configuration names

| Name in code and results | Configuration |
|---|---|
| `frozen` | Fixed frozen, or trailing frozen when the trailing threshold is applied to its scores |
| `levels/calibrated_frozen.py` | Calibrated frozen |
| `node_local` | Local |
| `fleet` | Shared |
| `node_local` or `fleet` with variant `clean` | Local or shared with the fault excluded from learning, learning from the original recordings |
| `rate_matched` | Local, step scaled by 1/N |
| `*_screened` | The configuration with the sensor check |
| `monthly_blind` | Monthly, all data |
| `monthly_filtered` | Monthly, self-masked |
| `monthly_oracle_pert` | Monthly, fault-excluded |
| `monthly_oracle` | Monthly, fault-excluded, also excluding labeled background events |
| `monthly_triggered` | Drift-triggered |
| `candi_*`, `m2n2_lr*_g*` | CANDI's six published settings and M2N2's nine learning-rate and decay pairs, selected on the CPU partition |
| `candi`, `m2n2_swat`, `m2n2_smd14`, `m2n2_smd21` | CANDI and M2N2 at their published update settings on M100 |
| `memstream_ordered`, `le` | MemStream, Le et al. |
| `memstream_unrestricted_ordered`, `le_unrestricted` | Unrestricted versions that learn without the selection step |
| `memstream_frozen`, `le_frozen` | The methods' own detectors kept frozen |

## What a replay writes

Each case goes to `results/configurations/<dataset>/[g<group>/]<detector>_s<seed>/<record>/<fault or natural>/<configuration>/`.

- `ledger.parquet` has one row per scored window, with `node`, `timestamp`, `score`, `admitted`, `mutation_id` (the update that used the window, or -1), `decision_ts` (its block) and `screened` (flagged by the sensor check).
- `twin.parquet` has the score of the unmodified window paired with each window with an added fault, for fault runs only. An alarm is fault-attributable when only the altered window alarms.
- `summary.json` holds the case settings, the fixed threshold and the window and update counts.
