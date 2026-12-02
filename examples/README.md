# FlagMega examples

Follow the [installation guide](../README.md#install) for the target backend.
The first two examples use a local safetensors checkpoint; the Qwen3.8 example
uses a GGUF checkpoint. All three need a matching PyTorch build for the
FlagTree runtime. Each example's README gives the directory its commands run from.

| Model | Example |
| --- | --- |
| Llama 3.2 1B BF16 | [NVIDIA H800](01-llama3.2-1b-bf16/nvidia-h800/README.md) |
| Qwen3 1.7B BF16 | [AMD RDNA](02-qwen3-1.7b-bf16/amd-rdna/README.md) |
| Qwen3.8 27B IQ4_XS | [NVIDIA RTX 5060 Ti](03-qwen3.8-27b-iq4/nvidia-rtx5060ti/README.md) |
