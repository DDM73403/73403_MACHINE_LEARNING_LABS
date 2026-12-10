\# Load test: Locust, 30 s per level, single uvicorn worker, CPU (Windows laptop)



| Concurrent users | Requests | Failures | Throughput (req/s) | p50 (ms) | p95 (ms) | p99 (ms) |

|---:|---:|---:|---:|---:|---:|---:|

| 1   | 5703 | 0 | 206.2 | 5   | 6   | 7   |

| 10  | 8264 | 0 | 278.9 | 35  | 41  | 46  |

| 50  | 8083 | 0 | 272.4 | 180 | 200 | 310 |

| 100 | 7931 | 0 | 266.9 | 370 | 400 | 570 |



\## Online vs offline (Lab 9)



| Measurement | p50 (ms) | p95 (ms) | p99 (ms) |

|---|---:|---:|---:|

| Lab 9 offline (model only, batch 1) | 0.63 | 0.94 | 1.59 |

| Lab 10 online, 1 user | 5 | 6 | 7 |

| Lab 10 online, 100 users | 370 | 400 | 570 |





\## Interpretation



\- \*\*Serving overhead:\*\* even with 1 user, online p50 (5 ms) is about 8x the offline model time (0.63 ms).

&#x20; The extra \~4 ms is HTTP, JSON parsing of 784 floats, Pydantic and range validation,

&#x20; softmax and response serialisation, and writing the log line. The model itself is only \~13% of the request time.

\- \*\*Saturation:\*\* throughput reaches its ceiling (\~270-280 req/s) at 10 users. Adding more users

&#x20; does not add throughput; requests just wait in a queue.

\- \*\*Queueing explains the latency growth (Little's law, latency ≈ users / throughput):\*\*

&#x20; 10/279 = 36 ms, 50/272 = 184 ms, 100/267 = 375 ms. These match the measured p50s (35, 180, 370 ms).

\- \*\*Tail latency:\*\* p99 grows faster than p50 at high load (310 ms at 50 users, 570 ms at 100),

&#x20; which is typical once the server is overloaded.

\- \*\*How to improve:\*\* more uvicorn workers (`--workers 4`), request micro-batching,

&#x20; a binary input format instead of JSON lists, and asynchronous/buffered logging.

