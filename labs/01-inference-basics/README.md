# Lab 01: Inference Basics

## Goal

Build intuition for the two phases of autoregressive LLM inference:

- **Prefill** processes the initial prompt, usually in parallel.
- **Decode** generates subsequent tokens one at a time while reusing cached
  state.

## Planned Experiment

Run a compact GGUF model through `llama.cpp` with Metal enabled. Vary prompt
length and output length, then compare time to first token, inter-token
latency, and throughput. Measurements in this lab will be labeled as measured
values from the local machine.

