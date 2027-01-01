// include/strata/core/runtime_option.hpp - a thread-safe getenv for option parsing (upstream Strata, MIT).
#pragma once
#include <cstdlib>
#include <cstddef>

namespace strata::core {
template<std::size_t N>
inline const char* runtime_option(const char* key, char (&buf)[N]) {
#if defined(_WIN32) && defined(_MSC_VER)
    std::size_t needed = 0;
    return getenv_s(&needed, buf, N, key) == 0 && needed ? buf : nullptr;
#else
    (void) buf;
    return std::getenv(key);
#endif
}
}  // namespace strata::core
