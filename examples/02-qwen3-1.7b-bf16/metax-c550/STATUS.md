# MetaX C550 ordinary paths: status and scope

The [example](README.md) exposes one strict `ordinary-fast` recipe for two
launch modes. Both modes use the same 261 ordinary model launches and 19 distinct
entries for the reviewed 28-layer Qwen3-1.7B BF16 checkpoint, 16×16 placement,
batch 1, and the reviewed distribution plan. Neither mode uses cooperative
kernels or an in-kernel grid barrier.

| Mode | Qualification shape | Historical paired steady-state result |
| --- | --- | --- |
| `graph` | 261 model kernels and one 4-byte feedback copy captured on the caller stream. The SDK reported 262 kernel-type nodes. | 4.0221 ms/token (248.63 tok/s) |
| `prebound` | 261 native ordinary submissions through the existing Triton launcher on a verified noncapturing stream. | 4.3368 ms/token (230.58 tok/s) |

The rates are from the same-card GPU7 resident comparison of the two qualified
artifacts, before the configuration refactor. They use 64 outputs per request
and 63 real Python delivery intervals; reset, prefill, capture and setup are
outside timing. They are not performance promises for other GPUs or results
from the latest source tree. Qualification compared raw logits, feedback, state,
full KV and the untouched complement. For a release, compare each rebuilt mode
with its corresponding frozen artifact and validate on an independently
reserved card.

The compiler can verify ordinary artifacts without running a device. GPU
execution and capture require the [matching external stack](README.md). Research
variants such as custom native launch loops, direct/canonical pointer launch,
and cooperative scheduling are not supported in the standalone ordinary runtime.
