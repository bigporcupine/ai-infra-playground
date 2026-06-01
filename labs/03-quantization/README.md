# Lab 03: Quantization

## Goal

Compare model formats such as FP16, Q8, and Q4 while tracking model size,
memory use, latency, and output differences.

## Planned Experiment

Download multiple GGUF quantizations of one compact model and run the same
prompt suite through the future `llama.cpp` backend adapter. This lab should
separate measured runtime results from descriptive model metadata.

