// core_cpp/include/stv/runtime/graph_executor.hpp
#pragma once

#include <string>
#include <vector>
#include <memory>
#include <unordered_map>
#include <array>
#include "stv/core/status.hpp"
#include "stv/core/tensor.hpp"
#include "stv/core/tensor_pack.hpp"
#include "stv/runtime/stvm_loader.hpp"
#include "stv/hal/device_context.hpp"
#include "stv/hal/vulkan_backend.hpp"
#include "stv/hal/gles32_backend.hpp"

namespace stv::runtime {

struct ExecutionResult {
    std::vector<float> pred_boxes;      // [N_det * 4]
    std::vector<float> pred_scores;     // [N_det]
    std::vector<int64_t> pred_classes;  // [N_det]
    std::vector<uint8_t> pred_masks;    // [N_det * H * W] (if segmentation enabled)
    int64_t num_detections = 0;

    void reset(bool release_memory = false) noexcept {
        num_detections = 0;
        if (release_memory) {
            std::vector<float>().swap(pred_boxes);
            std::vector<float>().swap(pred_scores);
            std::vector<int64_t>().swap(pred_classes);
            std::vector<uint8_t>().swap(pred_masks);
        } else {
            pred_boxes.clear();
            pred_scores.clear();
            pred_classes.clear();
            pred_masks.clear();
        }
    }
};

/**
 * @brief High-Performance Mobile & Desktop Inference Graph Executor.
 * Manages zero-copy execution of .stvm computational graphs across mobile Vulkan (Adreno/Mali),
 * OpenGL ES 3.2, Apple Metal 3, or host CPU Winograd SIMD engines.
 */
class GraphExecutor {
public:
    GraphExecutor();
    ~GraphExecutor();

    // Loads .stvm model from disk (supports both plaintext and AES-256-GCM encrypted weights)
    core::Status load_model(
        const std::string& stvm_filepath,
        const uint8_t* aes_key_256 = nullptr
    );

    // Configures preferred execution backend
    void set_backend(hal::BackendType backend);
    hal::BackendType get_backend() const noexcept { return active_backend_; }

    bool is_model_loaded() const noexcept { return model_loader_.is_loaded(); }
    const STVMHeader& get_header() const { return model_loader_.header(); }

    // End-to-end forward inference on input image
    core::Status forward(
        const float* input_chw,
        int64_t batch_size,
        int64_t height,
        int64_t width,
        float conf_threshold,
        ExecutionResult& out_result
    );

    // Queries model metadata
    int64_t get_num_obj_classes() const noexcept { return num_obj_classes_; }
    int64_t get_num_segm_classes() const noexcept { return num_segm_classes_; }
    int64_t get_num_queries() const noexcept { return num_queries_; }

private:
    STVMModelLoader model_loader_;
    std::vector<uint8_t> decrypted_weights_blob_;
    const uint8_t* active_weights_ = nullptr;

    hal::BackendType active_backend_ = hal::BackendType::kCPU;
    std::unique_ptr<hal::VulkanBackend> vulkan_backend_;
    std::unique_ptr<hal::GLES32Backend> gles_backend_;

    int64_t num_obj_classes_ = 2;
    int64_t num_segm_classes_ = 2;
    int64_t num_queries_ = 100;
    bool enable_segm_ = true;

    // Reusable inference scratchpads (Buffer Reuse)
    std::vector<float> scratch_nc4hw4_;
    std::vector<float> scratch_stage_out_;

    void parse_metadata();
};

} // namespace stv::runtime
