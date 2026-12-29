/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
// Portable foundation and specialization interfaces for C++17 and later.
#include "tensor.h"
#include "dtype.h"
#include "vector_ops.h"
#include "tensor_ops.h"
#include "tile.h"
#include "post_ops.h"
#include "shape_infer/matmul.h"
#include "shape_infer/reduce.h"
#include "shape_infer/window.h"
#include "shape_infer/vectorize.h"
#include "quant/block_view.h"
#include "memory/pipeline.h"
#include "memory/scratch.h"
#include "parallel/thread_pool.h"
#include "distributed/sharded_tensor.h"
#include "distributed/topology.h"
#include "ukernels.h"
#include "kernels/matmul.h"
#include "kernels/quantized_matmul.h"
#include "kernels/grouped_matmul.h"
#include "kernels/norm.h"
#include "kernels/elementwise_transform.h"
#include "kernels/reduce_softmax.h"
#include "kernels/gated_delta_rule.h"
#include "kernels/conv1d.h"
#include "kernels/kv_cache.h"
#include "kernels/ragged_attention.h"
#include "kernels/buffered_attention.h"
#include "kernels/moe_route.h"
#include "kernels/tensor_ops_kernels.h"

#if defined(FTT_ARCH_AMD)
#include "arch/amd/ukernels.h"
#include "arch/amd/quant_codec.h"
#include "arch/amd/memory.h"
#elif defined(FTT_ARCH_NVIDIA)
#include "arch/nvidia/ukernels.h"
#include "arch/nvidia/quant_codec.h"
#include "arch/nvidia/memory.h"
#elif defined(FTT_ARCH_ILUVATAR)
#include "arch/iluvatar/ukernels.h"
#include "arch/iluvatar/quant_codec.h"
#include "arch/iluvatar/memory.h"
#elif defined(FTT_ARCH_HEXAGON)
#include "arch/hexagon/ukernels_projection.h"
#elif defined(FTT_ARCH_SPACEMIT_K3)
#include "arch/spacemit/primitive_ops_policy.h"
#include "arch/spacemit/ukernels_ime.h"
#include "arch/spacemit/quant_codec.h"
#include "arch/spacemit/memory.h"
#elif defined(FTT_ARCH_ESPRESSIF_ESP32P4)
#include "arch/espressif/ukernels.h"
#include "arch/espressif/quant_codec.h"
#include "arch/espressif/memory.h"
#endif
