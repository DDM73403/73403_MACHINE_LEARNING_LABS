\# Lab 9: Benchmarking and Acceleration Concepts



Daisy Mwale, student number 73403



Machine: AMD Ryzen 7 7730U, 2 × 8 GB DDR4-3200, Windows, CPU only. Date: 2026-12-04.



\## Summary of results



| Question | Result |

|---|---|

| Single-sample latency (PyTorch, default 8 threads) | p50 0.64–0.74 ms, p95 0.88–0.94 ms, p99 0.96–1.59 ms over two runs |

| Cold start | First call 1.9–2.5 ms, about 2.6–4.0 × the steady-state p50 |

| Throughput vs batch size | Rises from 954 to a peak of 5,577 samples/s at batch 64, then falls at batch 128 |

| Thread scaling (batch 64) | 4.43 × speedup at 16 threads (28% efficiency); 3.79 × at 8 threads |

| Roofline | Matmul n ≥ 512 is compute-bound (54–59% of the assumed 512 GFLOP/s peak); element-wise add is memory-bound (33% of the assumed 51.2 GB/s peak) |

| Energy | 0.193 Wh for one training epoch, 0.233 Wh for 200,000 inferences (CodeCarbon estimates) |

| PyTorch vs ONNX Runtime | ONNX Runtime 3.55 × faster at batch 1 with 1 thread; the difference is about 5.5 × the run-to-run std of PyTorch |



\---



\## 1. Benchmark protocol (written before measuring)



The protocol was saved in `protocol.md` before any measurement script was run, and is reproduced here.



\### 1.1 Workload and goal

\- \*\*Workload:\*\* single-sample inference of the Lab 8 baseline Fashion-MNIST CNN (985,866 parameters, FP32, CPU only).

\- \*\*Input:\*\* a random tensor of shape 1 × 1 × 28 × 28, generated with seed 42.

\- \*\*Goal:\*\* characterise latency, throughput scaling, thread scaling and compute/memory limits of this model on this laptop, estimate energy and carbon, and compare PyTorch with ONNX Runtime.



\### 1.2 Metrics

| Metric | Definition |

|---|---|

| Latency percentiles | p50, p95, p99 of the wall-clock time of single calls, in ms |

| Throughput | batch size / p50 batch latency, in samples/s |

| Achieved FLOP/s | 2·n³ / time for an n × n matrix multiplication |

| Achieved bandwidth | 3·4·N / time for an element-wise add of N float32 values |

| Energy and carbon | CodeCarbon estimate, in kWh and kg CO₂ |



\### 1.3 Fixed parameters

| Parameter | Value |

|---|---|

| Warm-up | 10 calls, discarded (the cold-start study records the first calls separately) |

| Repetitions | 100 timed calls |

| Seed | 42 (Python/NumPy/PyTorch) |

| Timer | `time.perf\_counter` |

| Batch sizes | 1, 2, 4, 8, 16, 32, 64, 128 |

| Thread counts | 1, 2, 4, 8, 16 |

| Matmul sizes | 128, 256, 512, 1024, 2048 |

| Independent runs for the runtime comparison | 5 per runtime, alternating PyTorch and ONNX Runtime |

| Threads | Steps 2, 3, 5 and 6 used PyTorch's default (8 threads); Step 4 varied 1–16; Step 7 used 1 thread for both runtimes |



\### 1.4 Controlled conditions

Charger plugged in, other applications closed, same model file and same input for every run, no parallel jobs, the machine not touched during a measurement.



\### 1.5 Benchmark components

| Component | In this lab |

|---|---|

| Task | Single-sample image classification inference |

| Input | Fashion-MNIST shape, fixed-seed tensor |

| Model | Lab 8 baseline CNN (PyTorch `baseline.pt` and its ONNX export `baseline.onnx`) |

| Metrics | Section 1.2 |

| Baselines | 1 thread as the scaling baseline; PyTorch as the runtime baseline |

| Run rules | Warm-up, repetitions, seed and timer in Section 1.3 |

| Reproducibility | Scripts in `src/`, raw data in `results/`, plots in `figures/` |



\### 1.6 Known threats to validity

Thermal throttling and frequency scaling, background processes, the Windows power plan, memory-allocator effects, and run-to-run variation. Mitigations: warm-up, 100 repetitions, percentiles instead of means alone, and repeated independent runs for the comparison.



\### 1.7 Environment

Python 3.11.9, PyTorch 2.15.0 (CPU), ONNX Runtime 1.32.0, NumPy 2.4.6, CodeCarbon 3.3.3, Windows. CPU: AMD Ryzen 7 7730U (8 cores, 16 threads). Memory: two 8 GB DDR4 modules at 3200 MT/s.



\---



\## 2. Single-sample latency



Script: `src/bench\_latency.py`. After 10 untimed warm-up calls, 100 calls were timed individually (batch 1, PyTorch, default 8 threads). The script was run twice.



| Run | p50 (ms) | p95 (ms) | p99 (ms) | mean (ms) | std (ms) | first call (ms) |

|---|---|---|---|---|---|---|

| A | 0.743 | 0.877 | 0.961 | 0.762 | 0.067 | 1.949 |

| B (plotted) | 0.635 | 0.943 | 1.593 | 0.692 | 0.274 | 2.521 |



!\[Latency histogram](figures/latency\_hist.png)



\*\*Percentiles.\*\* In run A the tail is tight: p95 is 1.18 × and p99 is 1.29 × the p50. In run B the median is lower but the tail is much heavier: p99 is 2.5 × the p50 and the standard deviation is four times larger. The two runs therefore disagree most in the tail, and a single run would give a misleading picture of tail latency. Percentiles are more informative than the mean here because a few slow calls move the mean and the standard deviation but leave p50 almost unchanged.



\*\*Cold start.\*\* !\[Cold start](figures/cold\_start.png)

The first call after process start took 2.5 ms in run B, about 4 × the steady-state p50 (2.6 × in run A). In an informal first test the first call took 6.8 ms against 1.1 ms for the second. Reading the cold-start plot, calls 2 to 7 stay at about 1.0–1.1 ms, and the latency reaches about 0.7 ms only from call 8. The slowdown therefore lasts several calls, not only the first. This is consistent with one-time costs such as library initialisation and memory allocation and with the CPU settling after being idle, although I did not isolate the cause. Ten warm-up calls were enough but only just, because the last three cold calls were already close to steady state. The size of the first-call penalty changed between runs, so it should be described as a range, not a constant.



\---



\## 3. Throughput vs batch size



Script: `src/bench\_batch.py`, plot: `src/plot\_batch.py`. Throughput is batch size divided by the p50 batch latency.



| Batch | p50 (ms) | p95 (ms) | Throughput (samples/s) |

|---|---|---|---|

| 1 | 1.048 | 1.947 | 954 |

| 2 | 1.353 | 1.754 | 1,478 |

| 4 | 1.680 | 1.913 | 2,381 |

| 8 | 2.461 | 3.033 | 3,251 |

| 16 | 3.531 | 4.130 | 4,532 |

| 32 | 5.970 | 7.000 | 5,360 |

| 64 | 11.476 | 12.561 | 5,577 |

| 128 | 27.507 | 29.121 | 4,653 |



!\[Batch scaling](figures/batch\_scaling.png)



\*\*Where it stops improving.\*\* Throughput grows about 5.8 × from batch 1 to batch 64. Larger batches amortise the fixed cost of each call over more samples. The gains shrink quickly: going from batch 32 to 64 adds only 4%, so the curve is essentially flat after batch 32. Batch 64 is the peak, and at batch 128 throughput drops by about 17%.



\*\*Trade-off.\*\* Latency per batch rises with batch size, from about 1 ms at batch 1 to 27.5 ms at batch 128. Batching raises throughput but makes each individual request wait longer, so the best batch size depends on whether the application cares about latency or throughput.



\*\*Why the drop at 128 (hypothesis, not tested).\*\* The first convolution's output for 128 samples is about 12.8 MB (128 × 32 × 28 × 28 × 4 bytes), which is larger than a core's private cache, so memory traffic may begin to dominate. I did not measure cache behaviour, so this remains a hypothesis.



\*\*Consistency check.\*\* Batch 1 had p50 1.05 ms here but 0.64–0.74 ms in Step 2, which shows that measurements taken in different scripts and runs can differ by tens of percent.



\---



\## 4. CPU thread scaling



Script: `src/bench\_threads.py`, plot: `src/plot\_threads.py`. Batch size 64 (the throughput peak) with 1, 2, 4, 8 and 16 threads. Speedup is the 1-thread p50 divided by the p50 at that thread count, and efficiency is speedup divided by thread count.



| Threads | p50 (ms) | p95 (ms) | Throughput (samples/s) | Speedup | Efficiency |

|---|---|---|---|---|---|

| 1 | 38.752 | 51.015 | 1,652 | 1.00 | 1.00 |

| 2 | 20.949 | 28.893 | 3,055 | 1.85 | 0.92 |

| 4 | 15.456 | 16.142 | 4,141 | 2.51 | 0.63 |

| 8 | 10.222 | 10.775 | 6,261 | 3.79 | 0.47 |

| 16 | 8.755 | 11.452 | 7,310 | 4.43 | 0.28 |



!\[Thread scaling](figures/thread\_scaling.png)



\*\*Result.\*\* Scaling is close to ideal up to 2 threads and falls away from the linear line beyond that. At 8 threads the speedup is 3.79 × (ideal 8 ×). Going from 8 to 16 threads adds only 17%, because the CPU has 8 physical cores and the extra 8 threads are SMT threads sharing the same execution units.



\*\*Interpretation.\*\* Part of the work does not parallelise (Amdahl's law). A rough fit to the 8-thread point gives a parallel fraction of about 0.84, which predicts roughly 4.7 × at 16 threads against 4.4 × measured. Thread start-up and synchronisation and shared memory bandwidth probably also limit scaling, but these were not measured separately.



\*\*Caveats.\*\* The 1-thread run is the noisiest (p95 is 1.3 × p50), and the baseline of the speedup comes from this single measurement. The 8-thread p50 at batch 64 was 10.2 ms here and 11.5 ms in Step 3, an 11% difference between runs.



\---



\## 5. Roofline-style experiment



Scripts: `src/bench\_roofline.py`, `src/plot\_roofline.py`. PyTorch used 8 threads, FP32, 10 warm-up calls and the median of 100 calls (50 for the add).



\### 5.1 Peak values assumed

\- \*\*Peak compute:\*\* 8 cores × 2.0 GHz × 32 FLOP/cycle/core = \*\*512 GFLOP/s\*\*. The 32 FLOP/cycle assumes 2 FMA units per Zen 3 core, 8 FP32 lanes in a 256-bit register, and 2 FLOPs per FMA. This uses the base clock. The chip can boost up to 4.5 GHz, which would raise the peak to 1,152 GFLOP/s, but a laptop rarely sustains the boost clock. The core count and the FLOP/cycle figure should be checked against AMD's documentation.

\- \*\*Peak bandwidth:\*\* 3200 MT/s × 8 bytes × 2 channels = \*\*51.2 GB/s\*\*. The two memory modules suggest dual-channel operation, which was not independently confirmed. This is a theoretical peak.

\- \*\*Ridge point:\*\* 512 / 51.2 = \*\*10 FLOP/byte\*\*.



\### 5.2 Measurements

Arithmetic intensity (AI) for the matmul assumes ideal traffic (each of the three n × n matrices moved once): 2n³ / (3·4·n²) = n/6. For the add, 1 FLOP per 12 bytes gives 0.083 FLOP/byte.



| Workload | AI (FLOP/B) | Time | Achieved | % of peak | Classification |

|---|---|---|---|---|---|

| matmul n=128 | 21.3 | 0.095 ms | 44.3 GFLOP/s | 8.7% | Above the ridge, but limited by overhead |

| matmul n=256 | 42.7 | 0.230 ms | 145.7 GFLOP/s | 28.5% | Above the ridge, but limited by overhead |

| matmul n=512 | 85.3 | 0.964 ms | 278.3 GFLOP/s | 54.4% | Compute-bound |

| matmul n=1024 | 170.7 | 7.161 ms | 299.9 GFLOP/s | 58.6% | Compute-bound |

| matmul n=2048 | 341.3 | 60.417 ms | 284.4 GFLOP/s | 55.5% | Compute-bound |

| add, N = 2²⁵ | 0.083 | 24.017 ms | 16.8 GB/s (1.40 GFLOP/s) | 32.8% of bandwidth | Memory-bound |



!\[Roofline](figures/roofline.png)



\### 5.3 Classification

\- \*\*Element-wise add: memory-bound.\*\* Its intensity (0.083) is far below the ridge point (10). The bandwidth ceiling at that intensity is 51.2 × 0.083 = 4.3 GFLOP/s, and it achieved 1.4, which is the same 33% of peak bandwidth. Each array is 134 MB, far larger than the caches, so the data must come from main memory.

\- \*\*Matmul n ≥ 512: compute-bound.\*\* Intensities of 85–341 are well above the ridge point, and the achieved rate plateaus at about 280–300 GFLOP/s, 54–59% of the assumed peak.

\- \*\*Matmul n = 128 and 256.\*\* By intensity these are also above the ridge, but they reach only 9% and 29% of the peak. The matrices are small enough that call overhead and imperfect use of the 8 threads dominate, so they sit well below the roof without being memory-bound.



\### 5.4 Caveats

The ceilings are theoretical and the percentages depend on them. With the boost-clock peak (1,152 GFLOP/s) the compute-bound points would sit at about 25% of peak, while the classification would not change, because the ridge point only moves from 10 to 22.5 FLOP/byte and all large matmuls remain above it. Intensities are computed from ideal traffic; real traffic is higher.



\---



\## 6. Energy and carbon (CodeCarbon)



Script: `src/bench\_energy.py`. CodeCarbon's offline tracker was used with country `POL`, sampling every second. Training: one epoch of the baseline CNN on the 60,000 Fashion-MNIST training images (batch 128, Adam, from random initialisation). Inference: 20 passes over the 10,000 test images, 200,000 samples (batch 64).



| Run | Time | Energy | CO₂ | Energy per sample | CPU power | RAM power |

|---|---|---|---|---|---|---|

| Training, 1 epoch (60,000 samples) | 29.1 s | 0.193 Wh | 0.114 g | 0.0116 J | 13.1 W | 10 W |

| Inference (200,000 samples) | 38.2 s | 0.233 Wh | 0.137 g | 0.0042 J | 11.5 W | 10 W |



\*\*Reading the numbers.\*\* Average power was about 24 W for training and 22 W for inference, so the two runs draw similar power and the energy difference comes mainly from duration. A training sample costs about 2.8 × the energy of an inference sample, because it includes the backward pass and the weight update. One training epoch used about as much energy as roughly 166,000 inference samples. This illustrates the training-versus-inference argument of §18.3.4: training is a one-off cost, while inference energy accumulates with every request served over the life of a model. It is an illustration based on one epoch, not a measured lifetime total.



\*\*Why these are estimates.\*\*

1\. CodeCarbon did not read a power meter. CPU power of 11–13 W was not proportional to CPU utilisation (inference had higher utilisation but lower power), so it comes from a model; I did not verify which model.

2\. RAM energy is a fixed 10 W multiplied by the duration (for example 10 W × 29.1 s = 291 J = 0.0000808 kWh, matching the logged `ram\_energy`). It is not a measurement and makes up 42–45% of the total.

3\. Only CPU and RAM are counted. The display, SSD, charger losses, cooling and the integrated GPU (logged as 0 W) are not.

4\. The tracker runs in machine mode, so any other activity on the laptop is included.

5\. Carbon is energy multiplied by a country-average grid intensity for Poland (about 589 g CO₂/kWh implied by the logs), not the real grid mix at that moment.

6\. Each figure comes from a single run, so no uncertainty is available.



\---



\## 7. PyTorch vs ONNX Runtime



Scripts: `src/bench\_compare.py` (one runtime per process), `src/analyze\_compare.py`. Same protocol for both: batch 1, 1 thread (`torch.set\_num\_threads(1)` and ONNX Runtime `intra\_op\_num\_threads = 1`), the same input, 10 warm-up calls and 100 timed calls, CPU execution provider. Five independent processes per runtime, alternating PyTorch and ONNX Runtime so that slow drift of the machine affects both.



| Run | PyTorch p50 (ms) | ONNX Runtime p50 (ms) |

|---|---|---|

| 1 | 1.153 | 0.326 |

| 2 | 0.880 | 0.246 |

| 3 | 0.844 | 0.247 |

| 4 | 0.887 | 0.244 |

| 5 | 0.935 | 0.261 |

| \*\*Mean of the 5 p50 values\*\* | \*\*0.940\*\* | \*\*0.265\*\* |

| \*\*Run-to-run std\*\* | \*\*0.124\*\* | \*\*0.035\*\* |



!\[Comparison](figures/compare\_runs.png)



\*\*Correctness first.\*\* The two outputs for the same input differ by at most 4.8 × 10⁻⁶ in the logits and give the same predicted class, so both runtimes compute the same function and the timing comparison is meaningful.



\*\*Result.\*\* ONNX Runtime is 3.55 × faster (mean p50 0.265 ms against 0.940 ms, a difference of 0.675 ms). The difference exceeds the run-to-run variation: it is about 5.5 × the standard deviation of PyTorch's run p50 values and about 19 × that of ONNX Runtime. The ranges of the five p50 values do not overlap (PyTorch's best, 0.844 ms, is slower than ONNX Runtime's worst, 0.326 ms), and Welch's t statistic is 11.7. Both runtimes were slowest in the first pair, which I attribute to machine drift; I kept that run in the statistics.



\*\*Limits of the claim.\*\* Only five runs per runtime were taken, so the t statistic is a rough guide. All measurements are for one small model, batch 1, 1 thread and one laptop. For a model this small, PyTorch's per-call overhead may be a large part of the gap, so the result should not be generalised to larger models, larger batches or other hardware. ONNX Runtime also applies graph optimisations by default, which were not separated from the runtime's own speed.



\---



\## 8. Limitations



\- Several steps came from single runs (throughput, thread scaling, roofline, energy), and the repeated latency runs show that tail latency and the cold-start penalty vary between runs. These results should be read as typical values, not exact constants.

\- The roofline peaks are theoretical values derived from the specification, with the base clock assumed and dual-channel memory inferred from two modules.

\- Energy and carbon values are CodeCarbon estimates with the limits listed in Section 6.

\- Measurements were taken on a laptop with a background operating system; thermal state and power plan were not logged.

\- The comparison covers one model, one batch size and one thread count.



\## 9. How to reproduce



From the `LAB09` folder, with the virtual environment active and the charger plugged in:



```

python src\\bench\_latency.py

python src\\bench\_batch.py

python src\\plot\_batch.py

python src\\bench\_threads.py

python src\\plot\_threads.py

python src\\bench\_roofline.py

python src\\plot\_roofline.py

python src\\bench\_energy.py

del results\\compare\_runs.jsonl

for /L %i in (1,1,5) do (python src\\bench\_compare.py torch 1 \& python src\\bench\_compare.py onnx 1)

python src\\analyze\_compare.py

```



| Folder | Contents |

|---|---|

| `src/` | `common.py` (Lab 8 model and helpers), the benchmark scripts and the plotting scripts above |

| `models/` | `baseline.pt`, `baseline.onnx` from Lab 8 |

| `results/` | `latency.json`, `latency\_raw.csv`, `batch.json`, `threads.json`, `roofline.json`, `energy.json`, `emissions.csv`, `compare\_runs.jsonl`, `compare\_summary.json` |

| `figures/` | `latency\_hist.png`, `cold\_start.png`, `batch\_scaling.png`, `thread\_scaling.png`, `roofline.png`, `compare\_runs.png` |

