/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "ukernels.h"
#include "../../quant/codec.h"

namespace ftt::quant {
// Explicit integer accumulation for Q8 payloads; the default codec keeps
// the wire-format decoder and its ordered floating-point path.
using esp32p4_q8_dot = q8_packed_codec<q8_0, arch::esp32p4>;
} // namespace ftt::quant
