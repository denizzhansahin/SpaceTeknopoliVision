#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>
#include "stv/core/status.hpp"

namespace stv::scheduler {

struct BufferDescriptor {
    std::string id;
    std::string name;
    size_t size_bytes{0};
    int start_step{0};
    int end_step{0}; // inclusive: [start_step, end_step]
    size_t alignment{64};
    size_t assigned_offset{0};
};

struct ArenaPlan {
    size_t total_arena_size{0};
    size_t peak_memory{0};
    size_t persistent_memory{0};
    std::vector<BufferDescriptor> buffers;
    bool valid{true};
    std::string error_message;
};

inline bool buffers_overlap_in_time(const BufferDescriptor& a, const BufferDescriptor& b) noexcept {
    return std::max(a.start_step, b.start_step) <= std::min(a.end_step, b.end_step);
}

inline size_t align_up(size_t offset, size_t alignment) noexcept {
    if (alignment <= 1) return offset;
    size_t rem = offset % alignment;
    if (rem == 0) return offset;
    return offset + (alignment - rem);
}

class MemoryLifetimePlanner {
public:
    MemoryLifetimePlanner() = default;

    void set_persistent_memory(size_t bytes) noexcept {
        persistent_memory_ = bytes;
    }

    [[nodiscard]] size_t persistent_memory() const noexcept {
        return persistent_memory_;
    }

    void add_buffer(BufferDescriptor desc) {
        if (desc.alignment == 0) desc.alignment = 64;
        buffers_.push_back(std::move(desc));
    }

    void clear() noexcept {
        buffers_.clear();
        persistent_memory_ = 0;
    }

    [[nodiscard]] const std::vector<BufferDescriptor>& buffers() const noexcept {
        return buffers_;
    }

    // Computes timeline: vector of (time_step, total_live_bytes + persistent_memory)
    [[nodiscard]] std::vector<std::pair<int, size_t>> compute_timeline() const {
        if (buffers_.empty()) {
            return {{0, persistent_memory_}};
        }

        int min_step = buffers_[0].start_step;
        int max_step = buffers_[0].end_step;
        for (const auto& b : buffers_) {
            min_step = std::min(min_step, b.start_step);
            max_step = std::max(max_step, b.end_step);
        }

        std::vector<std::pair<int, size_t>> timeline;
        timeline.reserve(static_cast<size_t>(max_step - min_step + 1));

        for (int t = min_step; t <= max_step; ++t) {
            size_t live_bytes = 0;
            for (const auto& b : buffers_) {
                if (t >= b.start_step && t <= b.end_step) {
                    live_bytes += b.size_bytes;
                }
            }
            timeline.emplace_back(t, persistent_memory_ + live_bytes);
        }

        return timeline;
    }

    // Computes peak memory M_peak = M_persistent + max_t sum_{b: t in lifetime(b)} size(b)
    [[nodiscard]] size_t compute_peak_memory() const {
        auto timeline = compute_timeline();
        size_t peak = persistent_memory_;
        for (const auto& pt : timeline) {
            if (pt.second > peak) {
                peak = pt.second;
            }
        }
        return peak;
    }

    // Plans memory reuse offsets using first-fit algorithm with alignment
    [[nodiscard]] ArenaPlan plan_arena_offsets() const {
        ArenaPlan plan;
        plan.persistent_memory = persistent_memory_;
        plan.peak_memory = compute_peak_memory();
        plan.buffers = buffers_;

        if (plan.buffers.empty()) {
            plan.total_arena_size = 0;
            plan.valid = true;
            return plan;
        }

        // Sort buffer indices by start_step, then by size descending
        std::vector<size_t> indices(plan.buffers.size());
        for (size_t i = 0; i < indices.size(); ++i) indices[i] = i;

        std::sort(indices.begin(), indices.end(), [&](size_t i1, size_t i2) {
            if (plan.buffers[i1].start_step != plan.buffers[i2].start_step) {
                return plan.buffers[i1].start_step < plan.buffers[i2].start_step;
            }
            return plan.buffers[i1].size_bytes > plan.buffers[i2].size_bytes;
        });

        std::vector<bool> assigned(plan.buffers.size(), false);
        size_t max_arena_end = 0;

        for (size_t idx : indices) {
            auto& curr = plan.buffers[idx];
            size_t align = curr.alignment > 0 ? curr.alignment : 64;
            size_t candidate_offset = 0;

            bool placed = false;
            while (!placed) {
                candidate_offset = align_up(candidate_offset, align);
                size_t cand_end = candidate_offset + curr.size_bytes;
                bool conflict = false;
                size_t next_free_offset = candidate_offset + align;

                for (size_t prev_idx = 0; prev_idx < plan.buffers.size(); ++prev_idx) {
                    if (!assigned[prev_idx]) continue;
                    const auto& other = plan.buffers[prev_idx];

                    // Check temporal overlap
                    if (buffers_overlap_in_time(curr, other)) {
                        size_t other_end = other.assigned_offset + other.size_bytes;
                        // Check spatial overlap
                        if (std::max(candidate_offset, other.assigned_offset) < std::min(cand_end, other_end)) {
                            conflict = true;
                            if (other_end > next_free_offset) {
                                next_free_offset = other_end;
                            }
                        }
                    }
                }

                if (!conflict) {
                    curr.assigned_offset = candidate_offset;
                    assigned[idx] = true;
                    placed = true;
                    if (cand_end > max_arena_end) {
                        max_arena_end = cand_end;
                    }
                } else {
                    candidate_offset = next_free_offset;
                }
            }
        }

        plan.total_arena_size = max_arena_end;
        plan.valid = validate_plan(plan);
        if (!plan.valid) {
            plan.error_message = "Memory lifetime planner produced an invalid overlapping plan";
        }
        return plan;
    }

    // Validates that no two temporally overlapping buffers overlap in memory
    [[nodiscard]] static bool validate_plan(const ArenaPlan& plan) {
        for (size_t i = 0; i < plan.buffers.size(); ++i) {
            const auto& a = plan.buffers[i];
            size_t align = a.alignment > 0 ? a.alignment : 64;
            if (a.assigned_offset % align != 0) {
                return false;
            }
            size_t a_end = a.assigned_offset + a.size_bytes;

            for (size_t j = i + 1; j < plan.buffers.size(); ++j) {
                const auto& b = plan.buffers[j];
                if (buffers_overlap_in_time(a, b)) {
                    size_t b_end = b.assigned_offset + b.size_bytes;
                    // Check if memory intervals overlap
                    if (std::max(a.assigned_offset, b.assigned_offset) < std::min(a_end, b_end)) {
                        return false; // Spatial collision of live buffers!
                    }
                }
            }
        }
        return true;
    }

private:
    std::vector<BufferDescriptor> buffers_;
    size_t persistent_memory_{0};
};

} // namespace stv::scheduler
