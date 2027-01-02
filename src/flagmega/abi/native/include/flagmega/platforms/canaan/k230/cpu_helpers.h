// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: MIT
#pragma once

#include <ftt/ops/embedding/platforms/canaan/k230/embedding/kernel.h>
#include <ftt/ops/norm/platforms/canaan/k230/norm_stats/kernel.h>
#include <ftt/ops/norm/platforms/canaan/k230/norm_apply/kernel.h>
#include <ftt/ops/norm/platforms/canaan/k230/rms_norm/kernel.h>
#include <ftt/ops/attention/platforms/canaan/k230/rotary_embedding/kernel.h>
#include <ftt/ops/attention/platforms/canaan/k230/qkv_rope_with_cache/kernel.h>
#include <ftt/ops/elementwise/platforms/canaan/k230/elementwise/add.h>
#include <ftt/ops/matmul/platforms/canaan/k230/matmul_glu/kernel.h>
#include <ftt/ops/sampling/platforms/canaan/k230/greedy_sample/kernel.h>
#include <ftt/ops/attention/platforms/canaan/k230/paged_attention/kernel.h>
