// core_cpp/src/core/memory_gatekeeper.cpp
#include "stv/core/memory_gatekeeper.hpp"

#include <cstdlib>
#include <iostream>

#if defined(__APPLE__)
#include <mach/mach.h>
#include <malloc/malloc.h>
#elif defined(__linux__)
#include <unistd.h>
#include <fstream>
#include <malloc.h>
#elif defined(_WIN32)
#include <windows.h>
#include <psapi.h>
#endif

namespace stv::core {

MemoryGatekeeper& MemoryGatekeeper::instance() noexcept {
    static MemoryGatekeeper gatekeeper;
    return gatekeeper;
}

void MemoryGatekeeper::set_budget_bytes(size_t budget_bytes) noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    budget_bytes_ = budget_bytes;
}

size_t MemoryGatekeeper::get_live_rss_bytes() const noexcept {
#if defined(__APPLE__)
    task_vm_info_data_t vm_info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&vm_info), &count) == KERN_SUCCESS) {
        return static_cast<size_t>(vm_info.phys_footprint);
    }
    mach_task_basic_info info;
    mach_msg_type_number_t bcount = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, reinterpret_cast<task_info_t>(&info), &bcount) == KERN_SUCCESS) {
        return static_cast<size_t>(info.resident_size);
    }
    return 0;
#elif defined(__linux__)
    long rss_pages = 0;
    std::ifstream statm("/proc/self/statm");
    if (statm.is_open()) {
        long size = 0;
        statm >> size >> rss_pages;
        statm.close();
        long page_size = sysconf(_SC_PAGESIZE);
        if (page_size > 0 && rss_pages > 0) {
            return static_cast<size_t>(rss_pages * page_size);
        }
    }
    return 0;
#elif defined(_WIN32)
    PROCESS_MEMORY_COUNTERS pmc;
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        return static_cast<size_t>(pmc.WorkingSetSize);
    }
    return 0;
#else
    return 0;
#endif
}

size_t MemoryGatekeeper::get_phys_footprint_bytes() const noexcept {
#if defined(__APPLE__)
    task_vm_info_data_t vm_info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&vm_info), &count) == KERN_SUCCESS) {
        return static_cast<size_t>(vm_info.phys_footprint);
    }
    return get_live_rss_bytes();
#else
    return get_live_rss_bytes();
#endif
}

size_t MemoryGatekeeper::get_peak_rss_bytes() const noexcept {
#if defined(__APPLE__)
    mach_task_basic_info info;
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS) {
        return static_cast<size_t>(info.resident_size_max);
    }
    return 0;
#elif defined(__linux__)
    // Linux procfs status VmHWM (Peak Resident)
    std::ifstream status("/proc/self/status");
    if (status.is_open()) {
        std::string line;
        while (std::getline(status, line)) {
            if (line.rfind("VmHWM:", 0) == 0) {
                size_t kb = 0;
                if (sscanf(line.c_str(), "VmHWM: %zu kB", &kb) == 1) {
                    return kb * 1024;
                }
            }
        }
    }
    return get_live_rss_bytes();
#elif defined(_WIN32)
    PROCESS_MEMORY_COUNTERS pmc;
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        return static_cast<size_t>(pmc.PeakWorkingSetSize);
    }
    return 0;
#else
    return get_live_rss_bytes();
#endif
}

void MemoryGatekeeper::purge_system() noexcept {
#if defined(__APPLE__)
    malloc_zone_t* default_zone = malloc_default_zone();
    if (default_zone) {
        malloc_zone_pressure_relief(default_zone, 0);
    }
    malloc_zone_t* purgeable_zone = malloc_default_purgeable_zone();
    if (purgeable_zone) {
        malloc_zone_pressure_relief(purgeable_zone, 0);
    }
#elif defined(__linux__)
    malloc_trim(0);
#endif
}

bool MemoryGatekeeper::enforce_budget() noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    if (budget_bytes_ == 0) {
        return true; // Sınırsız
    }

    size_t live_rss = get_live_rss_bytes();
    // Bütçenin %90'ına yaklaşıldığında veya aşıldığında sistem tahliyesini tetikle
    if (live_rss >= static_cast<size_t>(budget_bytes_ * 0.90)) {
        purge_system();
        live_rss = get_live_rss_bytes();
        if (live_rss > budget_bytes_) {
            return false; // Bütçe aşıldı
        }
    }
    return true;
}

} // namespace stv::core

// C-ABI Dışa Aktarımları
extern "C" {

double stv_memory_get_live_rss_mb() {
    return stv::core::MemoryGatekeeper::instance().get_live_rss_mb();
}

double stv_memory_get_phys_footprint_mb() {
    return stv::core::MemoryGatekeeper::instance().get_phys_footprint_mb();
}

double stv_memory_get_peak_rss_mb() {
    return stv::core::MemoryGatekeeper::instance().get_peak_rss_mb();
}

void stv_memory_set_budget_mb(double mb) {
    size_t bytes = static_cast<size_t>(mb * 1024.0 * 1024.0);
    stv::core::MemoryGatekeeper::instance().set_budget_bytes(bytes);
}

int stv_memory_enforce_budget() {
    return stv::core::MemoryGatekeeper::instance().enforce_budget() ? 1 : 0;
}

void stv_memory_purge() {
    stv::core::MemoryGatekeeper::instance().purge_system();
}

}
