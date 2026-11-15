# Test log

One entry per test run. Each test uses data the model never trained or tuned on, runs once, and is
not followed by any tuning. Commit shown is the repository state when the test was run.

## 2026-11-15: T0 integrity + T1 component re-tests (commit fd9ec4c)

Notebook: `notebooks/final_component_tests.ipynb`, run by the user locally on CPU in the project `.venv`.
Results: `results/testing/final_20261115-143057/`.

**T0 (integrity): all 15 checks PASS.** Checkpoint hashes match their frozen configs, test sizes are
4,831 / 17,005 / 2,606, no training recorded, face-model and YOLO hashes match, the pipeline's default
distraction model (`sf50_all`, fine-tuned for the frontal dashcam) exists.

**T1 (re-test of the three frozen models): all PASS, byte-identical to the original runs.**

| Test | Data | Macro-F1 | Accuracy | Predictions changed vs original run |
| --- | --- | ---: | ---: | ---: |
| Distraction ResNet18 | State Farm test, 4,831 images, 5 drivers | 69.16% | 76.94% | 0 |
| Eye state EfficientNet-B0 (frozen cutoff) | RT-BENE test, 17,005 images, 3 drivers | 91.46% | 97.89% | 0 |
| Yawning EfficientNet-B0 | YawDD test, 2,606 crops, 14 driver groups | 95.55% | 98.85% | 0 |

Per-class detail worth knowing:

- Distraction: phone precision 96.5% but recall 70.4%; eating/drinking F1 87.4%; **talking to passenger recall only 14.1% (F1 22.1%)**, the weakest class even on the home dataset.
- Eye: open-eye F1 98.9%; closed/blinking precision 83.7%, recall 84.4% (F1 84.1%).
- Yawn: no-yawn F1 99.4%; yawn precision 97.1%, recall 86.9% (F1 91.7%).

Conclusion: the frozen models wired into the pipeline reproduce their documented test results exactly.
These are single-image benchmarks on the home datasets; they do not describe other cameras (see
`FINAL_RESULTS.md` for DMD) or temporal alert behaviour.

## 2026-11-15: T2 retention and T3 cross-camera tests (commit 2c62743 + src/eval/image_test.py)

Run by the agent on CPU: `python -m src.eval.image_test` (inference only, `test` split only).
Results: `results/testing/t2t3_20261115-191319/`.

| Test | Data | Model | Macro-F1 | Accuracy |
| --- | --- | --- | ---: | ---: |
| T2 (sanity + retention) | State Farm test, 4,831 images, 5 drivers | original | **0.6916** (reproduces T1 exactly) | 0.7694 |
| T2 | State Farm test | fine-tuned (`sf50_all`) | **0.7891** | 0.8483 |
| T3 (fresh) | 3MDAD test, 3,520 images, 8 drivers, 2 cameras | original | 0.2025 | 0.3097 |
| T3 (fresh) | 3MDAD test | fine-tuned (`sf50_all`) | 0.1802 | 0.2151 |

- T2: the fine-tuned model is better on State Farm test (+9.7 macro-F1, passenger F1 0.22 to 0.54, phone recall 0.70 to 0.87). The earlier claim that fine-tuning cost State Farm accuracy came from a 600-image validation subset and was wrong for the full test.
- T3: both models fail on 3MDAD. By camera (original / fine-tuned): side/wide RGB1 0.263 / 0.198, frontal-oblique RGB2 0.121 / 0.143. The fine-tuned model sends most phone and other images to "Passenger". Cause is camera shift (plus coarse 3MDAD labels); not tuned afterwards.
