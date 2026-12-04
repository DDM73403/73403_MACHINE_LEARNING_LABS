\# Lab 9 benchmark protocol (written before measuring)



CPU: AMD Ryzen 7 7730U (8 cores / 16 threads)

Model: Lab 8 baseline CNN (985,866 params), float32, CPU only

Input: 1x1x28x28 random tensor, fixed seed 42



Metrics: p50/p95/p99 latency, throughput, GFLOP/s, GB/s, energy, CO2

Warm-up: 10 calls (discarded)

Repetitions: 100 timed calls

Timer: time.perf\_counter

Batch sizes: 1, 2, 4, 8, 16, 32, 64, 128

Thread counts: 1, 2, 4, 8, 16



Conditions: charger plugged in, other apps closed, same model and input

Runs: \_\_\_ independent runs, report median and percentiles

Risks: thermal throttling, background processes, power plan

