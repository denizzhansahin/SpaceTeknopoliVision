// core_cpp/src/hal/vulkan/vulkan_mali_opt.cpp
#include "stv/hal/vulkan_mali_opt.hpp"
#include <algorithm>
#include <cctype>

namespace stv::hal {

bool VulkanMaliOpt::is_mali_device(const std::string& device_name) noexcept {
    std::string lower = device_name;
    std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return lower.find("mali") != std::string::npos;
}

core::Status VulkanMaliOpt::execute_mali_subgroup_simulated(
    const float* in_data,
    float* out_data,
    size_t total_elements,
    float scale,
    float bias
) {
    if (!in_data || !out_data) {
        return core::Status::InvalidArgument("Null pointer in execute_mali_subgroup_simulated");
    }

    // Process in 16-element subgroups (each element is an f16vec4 / 4-float pack)
    const size_t total_vectors = total_elements / 4;
    const size_t subgroup_size = get_optimal_subgroup_size(); // 16

    for (size_t chunk = 0; chunk < total_vectors; chunk += subgroup_size) {
        const size_t current_subgroup_len = std::min(subgroup_size, total_vectors - chunk);

        // 1. Calculate subgroupAdd reduction sum across active lanes
        float sum_k[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (size_t lane = 0; lane < current_subgroup_len; ++lane) {
            const float* vec = in_data + (chunk + lane) * 4;
            sum_k[0] += vec[0];
            sum_k[1] += vec[1];
            sum_k[2] += vec[2];
            sum_k[3] += vec[3];
        }

        // 2. Execute per-lane FMA and add subgroup reduction contribution
        for (size_t lane = 0; lane < current_subgroup_len; ++lane) {
            const float* in_vec = in_data + (chunk + lane) * 4;
            float* out_vec = out_data + (chunk + lane) * 4;

            for (int k = 0; k < 4; ++k) {
                out_vec[k] = in_vec[k] * scale + bias + (sum_k[k] * 0.01f);
            }
        }
    }

    return core::Status::OK();
}

} // namespace stv::hal
