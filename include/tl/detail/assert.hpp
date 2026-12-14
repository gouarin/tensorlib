#pragma once

#include <concepts>
#include <cstddef>
#include <type_traits>

namespace tl::detail
{
    // Report an out-of-bounds index, past its extent or negative, and abort. Compiled once,
    // in the library.
    [[noreturn]] void index_out_of_bounds(std::size_t index, std::size_t extent) noexcept;
    [[noreturn]] void negative_index(long long index, std::size_t extent) noexcept;

    // Host-side bounds check, on only with TL_ENABLE_ASSERTIONS. In constant evaluation an
    // out-of-bounds index is a compile error either way.
    template <std::integral I>
    constexpr void check_index(I index, std::size_t extent) noexcept
    {
#ifdef TL_ENABLE_ASSERTIONS
        if constexpr (std::is_signed_v<I>)
        {
            if (index < 0)
            {
                negative_index(index, extent);
            }
        }
        if (static_cast<std::size_t>(index) >= extent)
        {
            index_out_of_bounds(static_cast<std::size_t>(index), extent);
        }
#else
        static_cast<void>(index);
        static_cast<void>(extent);
#endif
    }
}
