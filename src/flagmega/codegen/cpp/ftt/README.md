# FTT infrastructure

FTT is the C++ header library behind FlagMega's C++ codegen. Its dimension, shape, vector,
storage, and operation APIs are adapted from `FlagLang/ntt` at `6f629828a`; adapted files keep
Canaan's Apache-2.0 notices in [`NTT-LICENSE`](NTT-LICENSE).

Include `<ftt/ftt.h>`. The common API supports C++17, CUDA host/device compilation, and a
freestanding RISC-V toolchain. Tensor views use caller-owned memory.

Source: [`include/ftt/`](include/ftt/) · Notes: [Kernel families](../../../../../docs/internals/kernels.md)
