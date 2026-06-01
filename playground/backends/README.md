# Backend Adapters

This directory is reserved for real inference-engine adapters.

The first target is `llama.cpp` with Metal support. MLX is the second target
for Apple Silicon-specific experiments. Adapters should report measured
metrics explicitly and expose a small common interface so labs can compare
simulations with real workloads.

