# BLAST-MOT API Reference Manual (English)

**`BLAST-MOT`** (*Ballistic & Latent Analysis for Self-evaluating Trackers in Multi-Object Tracking*) is a physics-informed, metamorphic, and unsupervised framework for evaluating multi-object tracking algorithms without requiring Ground Truth.

---

## 1. Quick Installation & Import

```bash
# Editable installation
git clone https://github.com/SpicyMip/BLAST-MOT-Themis.git
cd BLAST-MOT-Themis
pip install -e .
```

For the web interface and locked dependencies, follow the [installation guide](instalacion.md). This reference preserves details of the high-level API; for the current resource catalog and external tracker contract, see [Python integration](integracion_python.md).

```python
import blast_mot as bm
```

---

## 2. High-Level API (`BLASTMOT`)

### Class `bm.BLASTMOT`
Main orchestrator that runs all 3 evaluation modules and the 5-framework unsupervised confusion matrix benchmark suite.

#### Constructor
```python
bm.BLASTMOT(config: Union[dict, str, Path] = "config/default_config.yaml")
```
* **Parameters:**
  * `config` (*dict | str | Path*): Configuration dictionary or path to the YAML configuration file containing camera, ballistic, and threshold parameters.

#### Methods

##### `evaluate(tracks, run_mt_ideal=True) -> BLASTReport`
Executes the full evaluation pipeline over the given tracks.
* **Parameters:**
  * `tracks` (*TrackDict | pd.DataFrame*): Structured dictionary `{track_id: [Detection, ...]}` or raw `pandas.DataFrame` from tracker output.
  * `run_mt_ideal` (*bool*, default `True`): If `True`, computes in-memory analytical metamorphic robustness.
* **Returns:**
  * `BLASTReport` object containing consolidated metrics.

---

### Class `bm.BLASTReport`
Structured container of evaluation results.

#### Methods & Attributes
* `report.summary() -> str`: Returns a formatted text report with consolidated scores and the 5-methodology benchmark table.
* `report.sqe_result`: Module 1 (Statistical Quality Evaluation) output.
* `report.nis_result`: Module 2 (Ballistic EKF & NIS) output.
* `report.mt_report`: Module 3 (Metamorphic Robustness) output.
* `report.benchmark_report`: Output of the 5-framework unsupervised confusion matrix suite.
* `report.mcf_score` (*float*): A historical composite attribute still calculated by the implementation. The thesis excluded MCF from its reported results and conclusions; do not present it as a metric reported by the thesis.

---

## 3. Data Ingestion & Conversion (`TrajectoryParser`)

### Class `bm.TrajectoryParser`
Static utility class for loading and converting tracking files and DataFrames.

#### Methods

##### `TrajectoryParser.from_dataframe(df, min_track_length=1) -> TrackDict`
Converts an in-memory `pandas.DataFrame` into structured `TrackDict` format without disk I/O.
* **Parameters:**
  * `df` (*pd.DataFrame*): DataFrame containing standard MOT columns (`frame`, `track_id`, `bb_left`, `bb_top`, `bb_width`, `bb_height`) or flyrock tracker columns (`frame`, `track_id`, `u`, `v`, `area`, `peak_intensity`).
  * `min_track_length` (*int*, default `1`): Minimum frame count required to keep a track.
* **Returns:**
  * `TrackDict`: Dictionary `{track_id: [Detection, ...]}` sorted by `frame_id`.

##### `TrajectoryParser.load(path, min_track_length=1, delimiter=",") -> TrackDict`
Loads a MOTChallenge-format text file (`.txt` or `.csv`).
* **Parameters:**
  * `path` (*str | Path*): Path to the tracker output file.
  * `delimiter` (*str*, default `","`): Column delimiter.

---

## 4. Module 1: Statistical Quality (`SQEEvaluator`)

### Class `bm.SQEEvaluator`
Assesses intra-track morphological regularity, detecting false alarms (dust clutter) and ID switches using 2-component Gaussian Mixture Models (GMM) over aspect ratio and angular kink filters.

```python
sqe_eval = bm.SQEEvaluator(config)
sqe_result = sqe_eval.evaluate(tracks, video_frames=None)
```
* **Returned Attributes (`SQEResult`):**
  * `sqe_result.sqe_score` (*float*): Harmonic morphological quality index $\text{SQE} \in [0, 1]$.
  * `sqe_result.n_valid` (*int*): Count of morphologically valid tracks.
  * `sqe_result.n_false_alarms` (*int*): Count of spurious dust/clutter tracks.
  * `sqe_result.n_id_switches` (*int*): Count of bimodal identity swaps.

---

## 5. Module 2: Ballistic Physics Validation (`NISEvaluator`)

### Class `bm.NISEvaluator`
Contrasts each trajectory with the configured ballistic dynamics using the sigma-point filter and smoothed NIS residuals.

```python
nis_eval = bm.NISEvaluator(config)
nis_result = nis_eval.evaluate(tracks)
```
* **Returned Attributes (`NISResult`):**
  * `nis_result.phys_score` (*float*): Physical compliance score $\text{PhysScore} \in [0, 1]$.
  * `nis_result.n_valid` (*int*): Count of kinematically valid tracks ($\chi^2(2) \le 5.991$).
  * `nis_result.n_violations` (*int*): Count of physical/teleportation violations.

---

## 6. Module 3: Metamorphic Testing (`MetamorphicTestingEngine`)

### Class `bm.MetamorphicTestingEngine`
Evaluates tracker invariance under isomorphic geometric rotations (180°, flips), photometric illumination shifts, and sensor noise with domain-weighted soft-scoring.

```python
mt_engine = bm.MetamorphicTestingEngine(config)
mt_report = mt_engine.evaluate_ideal_robustness(tracks)
```
* **Returned Attributes (`MTReport`):**
  * `mt_report.rob_score` (*float*): Domain-weighted robustness score $\text{RobScore} \in [0, 1]$.
  * `mt_report.n_violations` (*int*): Count of violated metamorphic relations.
  * `mt_report.mr_results`: Dictionary mapping each test ID to its individual continuous score.

---

## 7. Suite of 5 Unsupervised Confusion Matrix Estimators

### Class `bm.UnsupervisedConfusionMatrixHub`
Orchestrates the 5 state-of-the-art mathematical frameworks to solve the Oracle Problem and compute $\widehat{\text{TP}}, \widehat{\text{FP}}, \widehat{\text{FN}}, \widehat{\text{TN}}$:

```python
hub = bm.UnsupervisedConfusionMatrixHub(config)
report = hub.evaluate_all(tracks, sqe_res=sqe_res, nis_res=nis_res)
print(report.comparison_table)
print(f"Consensus MCC: {report.consensus_mcc:.4f}")
```

#### Individual Estimator Classes:
1. **`bm.ForwardBackwardEstimator(drift_threshold_px=15.0)`**:
   Measures cyclic drift error $d_{FB}$ under Newtonian temporal reversibility.
2. **`bm.LatentClassEstimator(n_classes=3)`**:
   Fits a Multicriteria Latent Class Analysis (LCA) model over diagnostic vector $\mathbf{U}_i$ via EM.
3. **`bm.DawidSkeneEstimator()`**:
   Computes individual tracker stochastic error matrices $\mathbf{M}^{(k)}$ for multi-model consensus.
4. **`bm.RoyleLinkMillerEstimator(grid_x=128, grid_y=72)`**:
   Hierarchical 3D voxel ($30 \times 30\text{ px}$) occupancy model disentangling detection probability from clutter.
5. **`bm.GMPHDEstimator()`**:
   Random Finite Sets (RFS) GM-PHD filter estimating Poisson clutter intensity ($\lambda_c$) and target mass.

---

## 8. Minimal Jupyter Notebook Example

```python
import blast_mot as bm

# 1. Ingest tracker output directly from in-memory DataFrame
tracks = bm.TrajectoryParser.from_dataframe(df_tracks, min_track_length=5)

# 2. Run BLAST-MOT evaluation
evaluator = bm.BLASTMOT()
report = evaluator.evaluate(tracks)

# 3. Print full clinical diagnosis
print(report.summary())
```
