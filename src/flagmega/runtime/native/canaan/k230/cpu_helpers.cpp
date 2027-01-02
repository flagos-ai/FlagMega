// Copyright 2026 FlagOS Contributors
// Portions Copyright (c) 2023-2026 The ggml authors
// SPDX-License-Identifier: MIT
// Numerical source: ggml CPU ops.cpp and vec.h (MIT, ggml authors).
#include <flagmega/platforms/canaan/k230/cpu_helpers.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

#include <flagmega/platforms/canaan/k230/validation.h>
#include <ftt/ops/attention/platforms/canaan/k230/cache_detail.h>
#include <ftt/ops/norm/platforms/canaan/k230/norm_stats/detail.h>
#include <ftt/ops/norm/platforms/canaan/k230/norm_apply/detail.h>

#include "ftt/ops/embedding/platforms/canaan/k230/embedding/kernel.cpp"
#include "ftt/ops/norm/platforms/canaan/k230/norm_stats/kernel.cpp"
#include "ftt/ops/norm/platforms/canaan/k230/norm_apply/kernel.cpp"
#include "ftt/ops/norm/platforms/canaan/k230/rms_norm/kernel.cpp"
#include "ftt/ops/attention/platforms/canaan/k230/rotary_embedding/kernel.cpp"
#include "ftt/ops/attention/platforms/canaan/k230/qkv_rope_with_cache/kernel.cpp"
#include "ftt/ops/elementwise/platforms/canaan/k230/elementwise/add.cpp"
#include "ftt/ops/matmul/platforms/canaan/k230/matmul_glu/kernel.cpp"
#include "ftt/ops/sampling/platforms/canaan/k230/greedy_sample/kernel.cpp"
#include "ftt/ops/attention/platforms/canaan/k230/paged_attention/rows.cpp"
#include "ftt/ops/attention/platforms/canaan/k230/paged_attention/kernel.cpp"
