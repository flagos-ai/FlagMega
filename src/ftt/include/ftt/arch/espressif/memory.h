/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "arch_types.h"
#include "../../memory/dma.h"

namespace ftt::memory {
// The single-hart CPU path uses coherent byte copies into caller-managed SRAM.
using esp32p4_copy = dma_channel<arch::esp32p4>;
} // namespace ftt::memory
