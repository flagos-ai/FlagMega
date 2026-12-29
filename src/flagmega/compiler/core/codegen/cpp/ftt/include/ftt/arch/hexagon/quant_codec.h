/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "../../quant/legacy_ggml_panels.h"
#include "runtime.h"

namespace ftt::hexagon {
inline bool embedding_panels_shared() { return (ftt_hexagon_launch_flags & (1 << 2)) != 0; }
} // namespace ftt::hexagon
