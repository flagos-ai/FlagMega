# DreamWaQ FP32 on ESP32-P4

This example builds the deterministic DreamWaQ policy topology on the
`espressif-esp32p4` target. Five 45-element observations feed CENet's encoder
and its 19-element velocity and latent head. The actor takes that code and the
current 45-element observation and produces 12 joint actions. The graph has
236,352 multiply-accumulates and 237,471 FP32 parameters. The `Seeded DreamWaQ FP32 (seed 2023)` safetensors
checkpoint uses Xavier weights and small biases for compiler validation.
The parity gate compares the same seeded policy with PyTorch FP32.

The compiler baseline uses single-hart scalar C++ FTT. Its RV32IMAC build uses
soft-float arithmetic, one accumulator per output row, separate matmul, bias,
ELU, and concat calls, and the system `expf` for ELU. The artifact contains the
bufferized IR, generated C++, a bFLT runner, and a contiguous readonly weight
image with a verified digest.

## Run on the board

Use the supplied ESP32-P4-GY board running NOMMU Linux, with one 360 MHz hart
and 16 MiB PSRAM. The host needs PyTorch, safetensors, the Espressif C++20
compiler, and the Buildroot Linux compiler with `elf2flt`. For another
installation, set `ESP32P4_CXX` and `ESP32P4_CC` to the compiler executables.
The benchmark harness uses batch-mode SSH and a temporary bFLT on the board.
Set `ESP32P4_HOST` and `ESP32P4_KNOWN_HOSTS` for a different board.

Run from the FlagMega worktree root.

```sh
export PYTHONPATH="$PWD/src"
py=/home/sunnycase/miniconda3/envs/flagtree/bin/python
example=examples/06-dreamwaq/esp32p4

"$py" "$example/compile.py"
"$py" -m flagmega artifact verify "$example/.local/artifact"
"$py" "$example/benchmark/numerics.py"
"$py" "$example/benchmark/benchmark.py"
"$py" "$example/benchmark/profile_capture.py" --kernel-trace
"$py" "$example/benchmark/benchmark_sota.py" --per-op
```

Both implementations check eight seeded observation pairs for finite FP32
outputs, maximum absolute error at most `1e-4`, and cosine similarity at least
`0.999999` on every pair. Before inference, the scripts verify that each packed
readonly tensor matches the checkpoint byte for byte. Timing and profile records
include the board's live kernel, usable memory, and reported ISA, along with the
FlagMega Git HEAD. The default benchmark takes five runs of 50 warmup
and 50 measured steps per run. Each sample times the policy call graph on the
board with `CLOCK_MONOTONIC` and also records `rdcycle` deltas. The boundary
starts after input buffers are populated and ends when the action buffer is
ready. SSH, loading weights, warmup, and output serialization are outside
that boundary.

The ESP-DSP reference builds Espressif's upstream `dsps_dotprod_f32_ansi`
at commit `84c1e1abdc8cac1e72d788c7a21c4cb5817b04c4` with RV32IMAFC and
`-O3`. It uses the same FP32 tensors and observation pairs with the board's
hardware FPU. The upstream ARP4 hardware-loop entry faulted on this NOMMU
Linux build. [ESP-DSP source](https://github.com/espressif/esp-dsp/tree/84c1e1abdc8cac1e72d788c7a21c4cb5817b04c4)

## Optimization inputs

Use `device.vendor: espressif`, `device.model: ESP32-P4`,
`workload.mode: inference`, batch 1, `prompt_len: 0`, `gen_len: 1`, and metric
`latency_ms` with direction `lower` and unit `ms/step`. Dispatch these
benchmark scripts as `flagmega opt dispatch --kind command` jobs with
`--gpu` omitted. The profile script writes `profile.json`,
`graph-trace.json`, and optional `kernel-trace.json` in the job directory
when launched by `flagmega opt dispatch`. Pass that profile and its job ID
to `flagmega opt profile --file ... --job ...`. Artifact publication exports the
IR and `generated_kernels.cpp`.

`compile.py` pins the baseline ISA. For later trials, compile its
`.local/imported.py` with the regular CLI and set `ESP32P4_ISA` to
`rv32imafc_zicsr_zifencei` or `rv32imafc_zicsr_zifencei_xesppie` to enable
the FPU or the FPU and PIE. The build records the selected ISA and toolchain
commands in the artifact. Kernel selections and graph rewrites remain in the
target catalog and compiler pipeline.

## Board measurements

ESP32-P4-GY, NOMMU Linux 7.2.11, one 360 MHz hart, seeded FP32 checkpoint,
PyTorch 2.8.0 reference. The FTT build used Espressif GCC 14.2.0 and the
Buildroot bFLT linker.

| Implementation | Five runs (ms/step) | Median (ms/step) | Max absolute error |
| --- | --- | ---: | ---: |
| Scalar FTT, RV32IMAC | 148.45118496, 148.55931622, 148.38219874, 148.44758254, 147.91385248 | 148.44758254 | 5.662441253662109e-7 |
| ESP-DSP ANSI, RV32IMAFC | 17.42656870, 17.44524756, 17.66751506, 17.44573492, 17.49924626 | 17.44573492 | 6.407499313354492e-7 |

The on-board FTT trace captured all 20 operators. Its four largest hotspots
were `act_fc2.matmul`, `act_fc1.matmul`, `act_fc3.matmul`, and
`enc_fc1.matmul`. The baseline and ESP-DSP timing records are written to
`.local/runs.json` and `.local/sota/ansi/runs.json`, respectively.
