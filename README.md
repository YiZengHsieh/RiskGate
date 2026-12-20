# RiskGate — code for the IoT-J draft (2026-12-18, re-run)

Risk-controlled device–cloud deferral: an int8 logistic-regression device model, a HistGB cloud model, a
deferral score `s = u + 0.5·ν` (uncertainty + Mahalanobis novelty CDF), a conformal-risk-control threshold
(RiskGate-L / -R / -C) and an audited adaptive threshold for drifting streams. Every table, figure and
number in the paper was produced by this code.

## Layout
| Path | What it is | Algorithm 1 line |
|---|---|---|
| `riskgate/data.py` | loaders and features for Apnea-ECG, AFDB, NSL-KDD | features φd, φc |
| `riskgate/models.py` | `Int8LogReg`, `fit_cloud`, `Novelty`, `L2DRejector` | 1–3 |
| `riskgate/core.py` | `deferral_score`, `crc_threshold`, plug-in and Hoeffding thresholds | 5, 7 |
| `riskgate/policies.py` | the 15 compared policies, RiskGate-C, metrics | 8 |
| `riskgate/online.py` | `audited_aci` | 10–15 |
| `riskgate/pipeline.py` | record-disjoint splits, fitted models per split | – |
| `riskgate/energy.py` | energy model (assumed BLE / NB-IoT constants) | – |
| `scripts/` | download, cache, experiments, figures, tables (see `run_all.sh`) | – |
| `tests/test_core.py` | checks of the threshold rules and the long-run bound | – |

## Run
```bash
pip install -r requirements.txt
bash run_all.sh            # downloads about 30 MB of annotation files, runs everything (~5 min, 4 cores)
```
`run_all.sh` writes `results/*.json`, then `paper_generated/figures/*.pdf` and
`paper_generated/generated/` (tables and `numbers.tex`, the macro file that holds every number quoted in
the text). Copy those two folders next to `main.tex` of the Overleaf project to rebuild the PDF.

Set `OMP_NUM_THREADS=1` (done in `run_all.sh`); without it BLAS threads oversubscribe the process pool
and the run becomes very slow.

## Data
Only public annotation files are used: PhysioNet Apnea-ECG (`qrs`, `apn`), PhysioNet AFDB (`atr`, `qrs`)
from `physionet-open.s3.amazonaws.com`, and NSL-KDD (`KDDTrain+`, `KDDTest+`) from a GitHub mirror.
No raw signals, caches or result files are included in this archive.
