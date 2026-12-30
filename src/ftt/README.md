# FTT infrastructure

FTT is the C++ header library behind FlagMega's C++ codegen. Its dimension, shape, vector,
storage, and operation APIs derive from Canaan Inc.'s Apache-2.0 tensor-template headers.
Adapted files keep Canaan's Apache-2.0 notices in [`THIRD-PARTY-LICENSE`](THIRD-PARTY-LICENSE).

Include `<ftt/ftt.h>`. The common API supports C++17, CUDA host/device compilation, and a
freestanding RISC-V toolchain. Tensor views use caller-owned memory.

Source: [`include/ftt/`](include/ftt/) · Per-op header templates: `src/flagmega/compiler/ops/<domain>/codegen/cpp/include/ftt/ops/<domain>/` · FlagMega C ABI headers: `src/flagmega/abi/native/include/flagmega/` · Notes: [Kernel families](../../docs/design/03-targets-and-codegen.md#kernel-families)

## FTT v2

Include `<ftt/ftt_v2.h>` for the portable C++17/C++20 foundation. Existing code
using `<ftt/ftt.h>` can also define `FTT_ENABLE_V2`. Fixed tensors own stack
storage. Mixed and dynamic tensors borrow caller-provided storage. View
transformations borrow the same storage and retain element strides.

The portable quantized block layouts are defined in
[`specs/quant_formats.toml`](../../specs/quant_formats.toml).
After editing the spec, run `python scripts/generate_quant_specs.py --write`.
NVFP4 and block FP8 use inline scales in the reference codec. Tensor-wide
scaling and planar checkpoint buffers are handled by the caller.

The default DMA channel copies synchronously. A hardware channel can specialize
the same copy, commit and wait interface. The pipeline waits for each stage's
ticket before passing its data to the compute callback.

Build the independent tests from the repository root.

```sh
cmake -S src/ftt -B /tmp/ftt-tests -DCMAKE_CXX_COMPILER=clang++ -DFTT_SANITIZE=ON
cmake --build /tmp/ftt-tests
ctest --test-dir /tmp/ftt-tests --output-on-failure
```
