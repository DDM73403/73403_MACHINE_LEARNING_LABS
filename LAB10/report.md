\# Lab 10 – Deployment and MLOps



\*\*Student:\*\* Daisy Danai Mwale (ID 73403)

\*\*Repository:\*\* `DDM73403/73403\_MACHINE\_LEARNING\_LABS`, folder `LAB10/`

\*\*Milestone:\*\* deployed prototype – FastAPI inference service for the Fashion-MNIST CNN, with tests, CI, load testing and monitoring.



\---



\## 1. Final model artifact and schemas



| Item | Value |

|---|---|

| Model | `CNN` from Lab 7/8 (3 conv layers 32/64/128 + FC 768 → 10), baseline float32 variant |

| Artifact | `models/model.pt` (PyTorch `state\_dict`, 3.9 MB), same file used for the Lab 9 benchmarks |

| Dataset | Fashion-MNIST (10 clothing classes) |

| Lab 8 accuracy | 91.95 % (full 10 000-image test set) |



| Accuracy on the fixed 1000-image regression set | 92.70 % |



\*\*Input schema:\*\* JSON `{"image": \[\[float × 28] × 28]}`, a 28×28 grayscale image as float32 with values in \*\*\[0, 1]\*\* (pixel / 255).

The service then applies the same normalisation as training: `(x − 0.2860) / 0.3530`.



\*\*Output schema:\*\*

```json

{"prediction": 5, "probabilities": \[10 floats summing to 1], "confidence": 0.99, "latency\_ms": 1.8}

```



\## 2. REST service (FastAPI)



Files: `src/app.py`, `src/model.py`, `src/preprocess.py`, `src/monitoring.py`.



\- The model is \*\*loaded once at startup\*\* in the FastAPI `lifespan` handler and kept in memory.

\- `GET /health` returns `{"status": "ok", "model\_loaded": true}`.



\- `POST /predict` validates the input, runs the model under `torch.no\_grad()`, returns the 10 softmax probabilities, and logs the request.

\- \*\*Validation returns clear 400 errors\*\*. FastAPI's default 422 is replaced by 400:



| Bad request | Status | Message |

|---|---|---|

| 27×28 image | 400 | `Expected shape (28, 28), got (27, 28)` |

| values = 2.0 | 400 | `Pixel values must be in \[0, 1]` |

| NaN / infinite values | 400 | `Image contains NaN or infinite values` |

| wrong JSON body | 400 | `Invalid request body: expected {'image': 28x28 list of floats in \[0, 1]}` |



Manual check (`scripts/send\_request.py`): a valid image returned 200 with prediction 5 (true label 5, confidence 1.0), and all 3 invalid requests returned 400.



Run locally: `python -m uvicorn src.app:app`, then open http://127.0.0.1:8000/docs



\## 3. Tests (pytest)





`python -m pytest -v` → \*\*23 passed\*\*



| File | Type | What it checks |

|---|---|---|

| `tests/test\_preprocess.py` | Unit (11) | valid input accepted; wrong shape / type, out-of-range values and NaN rejected; tensor shape (single and batch); normalisation value |

| `tests/test\_api.py` | API with `TestClient` (6) | `/health`; valid `/predict` (10 probabilities summing to 1, correct label); 400 for shape, range and missing field; a log line is written |

| `tests/test\_regression.py` | Regression (1) | accuracy on 1000 fixed test images ≥ \*\*0.8995\*\* (= Lab 8 accuracy 0.9195 − 0.02). Result: \*\*0.9270, PASS\*\* |

| `tests/test\_drift.py` | Monitoring (5) | no alert on the same distribution; alert on a shifted distribution; PSI = 0 for identical data; both retraining triggers |



The 1000 regression images are chosen with a fixed seed (42) and stored in `data/test\_1000.npz`, so every run uses exactly the same set.



\## 4. Load test (Locust)



Setup: `locustfile.py`; each user posts real test images with no wait time. Each level ran for 30 s against one uvicorn worker on a CPU (Windows laptop).



| Concurrent users | Requests | Failures | Throughput (req/s) | p50 (ms) | p95 (ms) | p99 (ms) |



|---:|---:|---:|---:|---:|---:|---:|

| 1   | 5703 | 0 | 206.2 | 5   | 6   | 7   |

| 10  | 8264 | 0 | 278.9 | 35  | 41  | 46  |

| 50  | 8083 | 0 | 272.4 | 180 | 200 | 310 |

| 100 | 7931 | 0 | 266.9 | 370 | 400 | 570 |



\*\*Comparison with Lab 9 (offline):\*\*



| Measurement | p50 (ms) | p95 (ms) | p99 (ms) |

|---|---:|---:|---:|

| Lab 9 offline (model only, batch 1) | 0.63 | 0.94 | 1.59 |

| Lab 10 online, 1 user | 5 | 6 | 7 |

| Lab 10 online, 100 users | 370 | 400 | 570 |



\*\*Interpretation\*\*

\- \*\*Serving overhead:\*\* with 1 user, the online p50 (5 ms) is about 8× the offline model time (0.63 ms). The model is only about 13 % of the request time. The rest is HTTP, JSON parsing of 784 floats, Pydantic and range validation, softmax, response serialisation, and writing the log line.



\- \*\*Saturation:\*\* throughput reaches its maximum of about 270–280 req/s at 10 users. More users do not increase throughput; requests just queue.

\- \*\*Queueing:\*\* Little's law (latency ≈ users / throughput) predicts 10/279 = 36 ms, 50/272 = 184 ms and 100/267 = 375 ms. These match the measured p50 values (35, 180, 370 ms), which confirms that the extra latency is waiting time, not slower inference.

\- \*\*Tail latency:\*\* p99 grows faster than p50 under overload (310 ms at 50 users, 570 ms at 100).

\- \*\*Possible improvements:\*\* several uvicorn workers (`--workers 4`), micro-batching of requests, a binary input format instead of JSON lists, and asynchronous/buffered logging.



\## 5. Continuous integration (GitHub Actions)



Workflow: `.github/workflows/lab10-ci.yml`. It runs on \*\*every push\*\*: checkout → Python 3.11 → install CPU-only PyTorch and `requirements.txt` → `python -m pytest -v` inside `LAB10/`.



| Run | Commit | Result |

|---|---|---|

| #1 | Lab 10: FastAPI service, pytest tests, GitHub Actions CI | ✅ Success (57 s) |

| #2 | Deliberately failing CI run: threshold set to 0.99 | ❌ Failure: `AssertionError: Accuracy 0.9270 dropped below threshold 0.9900` (1 failed, 17 passed) |

| #3 | Restore regression threshold (Lab 8 accuracy − 0.02) | ✅ Success |



The failing run shows that the regression test acts as a \*\*quality gate\*\*: a model or threshold change that lowers accuracy below the agreed level blocks the pipeline.





!\[CI runs list](figures/ci\_runs.png)

!\[Deliberately failing run](figures/ci\_fail.png)



\## 6. Monitoring



\### 6.1 Request logging

Every `/predict` request appends one JSON line to `logs/requests.jsonl` (`src/monitoring.py`, thread-safe with a lock):



```json

{"time": "2026-12-10T20:47:54+00:00", "input\_hash": "3f9a1c...", "prediction": 5, "confidence": 0.9987, "latency\_ms": 1.84, "input\_mean": 0.28731}

```

Fields: UTC time, SHA-256 hash of the input (no raw image is stored), prediction, confidence, latency, and the image's mean brightness, which is used for drift detection.



\### 6.2 Drift detection

`src/drift.py` compares the \*\*mean brightness of the last 200 requests\*\* with a \*\*training reference\*\* (mean brightness of 5000 training images, `data/reference\_means.npy`) using:



\- the \*\*two-sample KS test\*\* (`scipy.stats.ks\_2samp`): alert if \*\*p < 0.01\*\*

\- the \*\*PSI\*\* (10 quantile bins from the reference): alert if \*\*PSI > 0.2\*\*



Every check is written to `logs/drift.jsonl` with level `OK` or `ALERT`.



\### 6.3 Drift simulation and alert

`scripts/simulate\_drift.py` sends 200 normal test images through the service, then the same 200 images made brighter (+0.3, clipped to \[0, 1]), simulating a new camera or new lighting conditions.



| Phase | Accuracy | KS p-value | PSI | Result |

|---|---:|---:|---:|---|

| Normal traffic | 0.955 | 6.11e-02 | 0.073 | OK |

| Shifted traffic | 0.735 | 7.37e-107 | 8.516 | \*\*ALERT\*\* |



Evidence from `logs/drift.jsonl`:

```json

{"time": "2026-12-10T20:47:54.344004+00:00", "level": "OK", "n\_recent": 200, "ks\_stat": 0.0944, "ks\_p\_value": 0.06111, "psi": 0.0726, "alert": false}



{"time": "2026-12-10T20:47:55.345775+00:00", "level": "ALERT", "n\_recent": 200, "ks\_stat": 0.7376,

