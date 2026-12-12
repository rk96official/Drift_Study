# Measurement Study

Measurement study of adaptive anomaly detectors on HPC node telemetry. Detectors that keep learning after deployment cut false alarms as the system drifts, but they also learn persistent faults as normal. This repository injects faults into recorded telemetry, replays every update configuration over it, and measures how long each one stays able to see the fault.

Two systems are studied.

- **CPU partition**: 110 nodes of a production cluster, one-minute telemetry from January to September 2026. The detectors train on Jan 1 to Feb 14, development covers May and June, and test covers August and September.
- **Marconi100 (M100)**: the public Marconi100 release, 15-minute telemetry in eight rack groups, with group g1 used for training and development. Its recorded availability events give a second measure besides injected faults.

Two detectors are trained on each system, an MLP autoencoder (MLP-AE) and a GRU forecaster, with five seeds.

## How the study works

1. **Faults** are added to the recorded telemetry when a node is loaded, so the original recordings stay untouched. The general families are offset, ramp, variance, stuck and correlation break. The thermal faults are heat ramps that raise temperatures by 3, 6 or 9 C over 7 or 28 days, and two physically coupled faults, thermal interface degradation and airflow loss, where the fans respond.
2. **Placements** put a fault on one node from an onset time. Eight rotations per period move the fault across nodes, 109 placements in all on the CPU partition and 12 per cell on M100.
3. **Replay** runs each configuration over the stream hour by hour. Every window is scored by the current model before the model may learn from it, so a fault the model learns stops raising alarms.
4. **Reads** apply thresholds to the saved scores afterwards and compare every configuration at the same background alarm burden.

## Configurations

| Name | What it does |
|---|---|
| Fixed frozen | The trained model and its validation threshold, never updated |
| Trailing frozen | The frozen model with a trailing q0.99 threshold over the last 168 hours |
| Calibrated frozen | The frozen model with alarm levels set per node and hour by a model fitted on the frozen scores of nodes without faults |
| Local | A gated linear correction on the frozen detector's input and output, one per node, updated every hour |
| Local, step scaled by 1/N | Local with each node's step scaled by one over the number of nodes |
| Shared | One correction for all nodes, updated every hour |
| Monthly, all data | Full retraining on the first of each month on everything seen |
| Monthly, self-masked | Monthly retraining that leaves out windows the model itself flagged |
| Monthly, fault-excluded | Monthly retraining with the injected fault removed, a control |
| Drift-triggered | The monthly all-data refit, run whenever a Kolmogorov-Smirnov test finds drift in the fleet's scores |
| CANDI, M2N2 | Published selective update methods, at settings chosen on development data |
| MemStream, Le et al. | Published methods that bring their own detector, with and without their selection step (unrestricted) |

Local and Shared run with a sensor check that keeps flatline and implausible-rate windows out of learning. Local, Shared and monthly retraining also have fault-excluded versions that learn from the original recordings, so the effect of learning from the fault can be measured.

## Measures

- **Fault-attributable alarm**: every window with an injected fault is scored together with its unmodified window, under the same model and threshold. An alarm counts only when the altered window alarms and the unmodified one does not.
- **D**: the alarm-rate difference between the windows with the fault and their unmodified versions. It measures how visible the fault is.
- **Silent fault-days**: the share of days with the fault active that produce no fault-attributable alarm.
- **Alarm burden**: background alarm episodes per node-day on the recordings without injected faults. Configurations are compared at a matched burden, 1.5 times trailing frozen unless stated.

## Results

All figures are in [visualization/figures](visualization/figures) and the tables in [visualization/tables](visualization/tables).

### Fig. 1, why it matters

![Fig. 1](visualization/figures/fig1_motivation.png)

(a) Idle-node fan power rises from about 30 W in January to over 100 W in September, and the fixed MLP-AE's alarm burden rises with it, to 1.66 times its validation rate in August and September. Drift is real, which is why operators adapt. (b) On one node with a slow 9 C heat ramp, the frozen model keeps alarming, while monthly retraining that masks its own alarms stops seeing the fault after the Sep 1 refit.

### Fig. 3, local adaptation detects the fault and then goes silent

![Fig. 3](visualization/figures/fig3_thermal_visibility.png)

Under the 7-day 9 C heat ramp in the test period, both configurations detect almost every placement at least once. Calibrated frozen stays silent on 32 % (MLP-AE) and 13 % (GRU) of fault-days, while Local stays silent on 87 % and 90 %, with a median longest silent stretch of 28 and 25 days. At the matched offsets both configurations reach nearly the same background rate, 2.54 and 2.55 episodes per node-day for MLP-AE and 3.71 and 3.73 for GRU, against targets of 2.69 and 3.85 ([achieved_rates](results/evaluation/cpu-partition/achieved_rates)).

### Table 4, each configuration as deployed

[table4_saved_settings.csv](visualization/tables/table4_saved_settings.csv) gives the burden and silent fault-days of each configuration at its own threshold, without matching the burden, as a change from fixed frozen (1.47 episodes per node-day and 38.4 % silent for MLP-AE, 1.74 and 12.4 % for GRU). Local raises both, by +0.90 episodes and +49.3 points for MLP-AE and +2.58 and +77.8 for GRU. No configuration is better than fixed frozen on both axes except CANDI under the MLP-AE.

### Table 5, at matched burden

[table5_silent_matched.csv](visualization/tables/table5_silent_matched.csv) gives silent fault-days at matched burden for every configuration, period and detector. Local reaches 78 to 90 %, against 10 to 32 % for calibrated frozen. The fault-excluded versions of Local and Shared fall back to 14 to 36 %, so the silence comes from learning the fault. An audit of every Local update finds 9.5 updates that lower the alarms on faulty windows for each one that raises them (MLP-AE), and 4.5 to 1 (GRU).

### Fig. 4, retraining after a late onset

![Fig. 4](visualization/figures/fig4_late_onset.png)

The heat ramp starts on Aug 15, two weeks before the Sep 1 refit, on 108 placements. Local detects none of them early, while calibrated frozen detects 63 of 95 and Local learning from the original recordings 65 of 92. Monthly retraining on all data detects 107 of the 108 placements before the refit and loses them after it, self-masked retraining loses them too, and fault-excluded retraining keeps them.

### Fig. 5, the general fault families

![Fig. 5](visualization/figures/fig5_family_matrix.png)

The change in D against each configuration's frozen version for offset, ramp, variance, stuck and correlation-break faults, in the test period. Local lowers D on every family under both detectors, by up to 19 points. The other configurations move D by a few points either way, and fault-excluded monthly retraining never lowers it under the MLP-AE. Bold cells have a 95 % interval that excludes zero.

### Fig. 6, robustness

![Fig. 6](visualization/figures/fig6_robustness.png)

(a) Local leaves at least 45 more silent points than calibrated frozen at every matched alarm level, in both periods. (b) The gap is already 24 (MLP-AE) and 42 (GRU) points at a 3 C rise, and grows with the rise. (c) Shared adaptation goes silent more often when more nodes carry the fault, from 53 % to 92 % (MLP-AE) between 12 and 109 stuck nodes.

### Fig. 7, a smaller learning rate

![Fig. 7](visualization/figures/fig7_learning_rate.png)

(a) Lowering Local's learning rate from 0.1 to 0.001 lowers its silent fault-days on test only from 87 % to 78 % (MLP-AE) and from 90 % to 80 % (GRU), still at least 45 points above calibrated frozen. (b) The smaller rate also follows the drift less, leaving 5.48 and 6.84 times as many unmodified windows above the February threshold as in February, against 4.39 and 4.36 at 0.1.

### Fig. 8, Marconi100

![Fig. 8](visualization/figures/fig8_m100.png)

On M100 the adaptive configurations recall slightly more of the recorded events than trailing frozen (35.5 % for MLP-AE) but lower D on injected faults, while calibrated frozen trades a little event recall for a higher D. Under the 9 C ramp, Local with the sensor check stays silent 25.7 points more than calibrated frozen (MLP-AE).

### Tables 6 to 9, sensitivity and follow-up

- [table6_training_seeds.csv](visualization/tables/table6_training_seeds.csv): Local minus calibrated frozen in silent fault-days for training seeds 0 to 4. All 20 differences lie between 55 and 81 points and every 95 % interval excludes zero.
- [table7_learning_rate.csv](visualization/tables/table7_learning_rate.csv): silent fault-days and fixed-threshold crossing ratio of Local at learning rates 0.1 to 0.001, beside the frozen references and the step scaled by 1/N.
- [table8_m100_temperature.csv](visualization/tables/table8_m100_temperature.csv): mean core temperature changes on M100. The seven-day 9 C ramp adds a median 8.8 C by day 7, while the unmodified recordings change by a median 7.0 C and a 90th percentile of 19.6 C over the same span.
- [table9_after_detection.csv](visualization/tables/table9_after_detection.csv): the longest stretch without a fault-attributable alarm, counted from the day after both configurations first detected the fault. On test, the median is 21 days under Local and 6 under calibrated frozen for MLP-AE, and 25 and 2 for GRU.

## Layout

| Folder | What it holds |
|---|---|
| `preprocessing/` | Raw recordings to per-node tables, labels and reference masks, the sensor check, and the fault families, placements and the overlay that adds a fault when a node is loaded |
| `anomaly_detectors/` | The MLP-AE and GRU, their training, every update configuration, and the replay that scores each window before learning from it |
| `runs/` | Which replays to run, by system, configuration and fault, and the audit of single Local updates |
| `evaluation/` | Reads that turn replays into matched-burden alarm shares, silent fault-days, event recall and the update audit counts |
| `visualization/` | The figures and tables above |

## Data

Raw data go in `datasets/`. Preprocessing expects this layout:

```
datasets/
  cpu-partition/
    raw_repacss_01_09/
      zen4/               per-node telemetry of the CPU partition (idrac, public, slurm)
      h100/               the same for the GPU partition, needed for the facility events and labels
      infra/              rack power, cooling and facility channels (irc, pdu, public)
      slurm_accounting/   jobs.psv, job_steps.psv, node_events.psv
    annotations/
      fault_campaign.csv  the recorded fault campaign
      operator_events.csv operator-logged facility events
  m100/
    aggregated/extracted/<node>.parquet
```

For Marconi100, download the Zenodo record 7541722 ("M100 dataset: time-aggregated data for anomaly detection") and extract the node files of every rack into `datasets/m100/aggregated/extracted/`, for example `tar -xf 1.tar -C datasets/m100/aggregated/extracted`.

## Reproducing

Every step is a SLURM job submitted from the repository root. Finished replays and reads are skipped, so a stopped job can be resubmitted.

1. `bash setup_venv.sh` builds `.venv` from `requirements.txt` and makes the job log folders. `bash setup_external.sh` fetches Le et al.'s code at a pinned commit.
2. With `datasets/` in place, `sbatch preprocessing/run_preprocessing.slurm` builds the tables and fault placements of both systems into `results/preprocessing/`.
3. `sbatch anomaly_detectors/run_detectors.slurm` trains both detectors, five seeds each. `sbatch anomaly_detectors/configurations/selective/fit_own_detectors.slurm` then fits the detectors of MemStream and Le et al.
4. `runs/run_cpu.slurm` and `runs/run_m100.slurm` run the replays, and `runs/run_update_audit.slurm` the update audit. Their headers list the parts in order, with the reads of step 5 that some parts need first.
5. `evaluation/run_cpu_read.slurm` and `evaluation/run_m100_read.slurm` run the reads, in the order given in their headers. The learning-rate and seed runs are `PART=learning_rate` and `PART=test_seeds` of `runs/run_cpu.slurm`, read with `READ=learning_rate` and `READ=seeds`. `READ=after_detection` and `READ=achieved_rates` read the main thermal runs again, and `READ=temperature_changes` of the M100 read measures the temperature changes of Table 8.
6. `sbatch visualization/run_visualization.slurm` draws the figures and writes the tables.
