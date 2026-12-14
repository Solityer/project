#pragma once

#include <algorithm>
#include <cstddef>
#include <thread>

#ifdef __linux__
#include <sched.h>
#endif

namespace gatzk::util
{
    inline std::size_t available_cpu_threads()
    {
#ifdef __linux__
        cpu_set_t visible;
        CPU_ZERO(&visible);
        if (::sched_getaffinity(0, sizeof(visible), &visible) == 0)
            return std::max(1, CPU_COUNT(&visible));
#endif
        return std::max(1U, std::thread::hardware_concurrency());
    }
}
