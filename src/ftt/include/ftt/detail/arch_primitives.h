/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

// Shared target arch_types + primitive_ops dispatch included ahead of op headers
// by both <ftt/ftt.h> and direct <ftt/ftt_v2.h> consumers.
#if defined(FTT_ARCH_ILUVATAR)
#include "../arch/iluvatar/arch_types.h"
#include "../arch/iluvatar/primitive_ops.h"
#elif defined(FTT_ARCH_NVIDIA)
#include "../arch/nvidia/arch_types.h"
#include "../arch/nvidia/primitive_ops.h"
#elif defined(FTT_ARCH_AMD)
#include "../arch/amd/arch_types.h"
#include "../arch/amd/primitive_ops.h"
#include "../arch/amd/host_api.h"
#elif defined(FTT_ARCH_ESPRESSIF_ESP32P4)
#include "../arch/espressif/arch_types.h"
#include "../arch/espressif/primitive_ops.h"
#elif defined(FTT_ARCH_CPU)
#include "../arch/cpu/arch_types.h"
#include "../arch/cpu/primitive_ops.h"
#elif defined(FTT_ARCH_HEXAGON)
#include "../arch/hexagon/arch_types.h"
#include "../arch/hexagon/primitive_ops.h"
#elif defined(FTT_ARCH_SPACEMIT_K3)
#include "../arch/spacemit/arch_types.h"
#include "../arch/spacemit/primitive_ops.h"
#endif

#if defined(FTT_ARCH_ILUVATAR) || defined(FTT_ARCH_NVIDIA) || defined(FTT_ARCH_ESPRESSIF_ESP32P4) || \
    defined(FTT_ARCH_HEXAGON) || defined(FTT_ARCH_SPACEMIT_K3) || defined(FTT_ARCH_AMD) || \
    defined(FTT_ARCH_CPU)
#include "../primitive_ops.h"
#endif
