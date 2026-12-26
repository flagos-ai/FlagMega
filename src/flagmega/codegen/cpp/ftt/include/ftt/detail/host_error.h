/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <cstdlib>
#include <stdexcept>

namespace ftt::detail {
template<class Error>
[[noreturn]] inline void host_error(const char *message) {
#if defined(__cpp_exceptions)
    throw Error(message);
#else
    (void)message;
    std::abort();
#endif
}
}
