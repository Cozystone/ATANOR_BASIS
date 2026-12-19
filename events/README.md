# CPU event clock, registered before execution

Scope is scheduling only. No model training, GRU comparison or claim of
solving delayed credit. One CPU thread, float64, 256 cells, 32 blocks of
8, decay 0.997 per tick. A signed impulse adds a fixed synaptic vector,
clipped to [-1,1]. Dense reference decays every cell and applies only
the supplied sparse impulses. Lazy variant uses block timestamps and a
shared precomputed decay table for short gaps, analytic power otherwise.
Both consume identical ordered sparse input, return the entire final
state, and include all per-stream state initialization. No dense readout
each tick. Separately report the cost of forming events from dense flags.
Measure full snapshots every tick as a diagnostic where laziness loses.
Baseline and lazy code use the same compiler and precision.

Independent Bernoulli activation per block with p=0.01,0.10,1.00. Six
streams per density, 32768 ticks each, seeds 101-106. Warm up before
timing. Median of 7 interleaved repetitions per stream, then median of
six paired speed ratios. Report all, including regressions. Check max
absolute state discrepancy <=1e-5 at final and at intermediate prefixes.
Thresholds on sparse input: >=5x at 1%, >=2x at 10%, time <=1.20 of
reference at 100%. All required. No retuning after seeing results.
Trace generation, precomputed constants and JIT excluded. Any measured
benefit applies only to this block workload and output contract.
