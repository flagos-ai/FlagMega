// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <limits>
#include <vector>
#if defined(__riscv_vector)
#include <riscv_vector.h>
#include <ftt/arch/riscv64/primitive_ops.h>
#endif

namespace ftt::ops::conv::rvv::speech {

#include "speech/projection.h"
#include "speech/normalization.h"
#include "speech/convolution.h"
#include "speech/delay.h"
#include "speech/im2col_norm.h"
#include "speech/elementwise.h"
#include "speech/snake_lstm.h"
#include "speech/stft_fft.h"
#include "speech/convolution_f16.h"
#include "speech/lstm_quantized.h"

} // namespace ftt::ops::conv::rvv::speech
