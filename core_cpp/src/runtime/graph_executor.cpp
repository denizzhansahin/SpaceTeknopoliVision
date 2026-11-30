// core_cpp/src/runtime/graph_executor.cpp
#include "stv/runtime/graph_executor.hpp"
#include <iostream>
#include <cstring>
#include <cmath>

namespace stv::runtime {

GraphExecutor::GraphExecutor() {
    vulkan_backend_ = std::make_unique<hal::VulkanBackend>();
    gles_backend_ = std::make_unique<hal::GLES32Backend>();
}

GraphExecutor::~GraphExecutor() = default;

void GraphExecutor::set_backend(hal::BackendType backend) {
    active_backend_ = backend;
    if (active_backend_ == hal::BackendType::kVulkan && !vulkan_backend_->is_initialized()) {
        vulkan_backend_->initialize();
    } else if (active_backend_ == hal::BackendType::kOpenGLES32 && !gles_backend_->is_initialized()) {
        gles_backend_->initialize_surfaceless_egl();
    }
}

core::Status GraphExecutor::load_model(
    const std::string& stvm_filepath,
    const uint8_t* aes_key_256
) {
    if (!model_loader_.load_from_file_mmap(stvm_filepath)) {
        return core::Status::RuntimeError("Failed to open or map .stvm file: " + stvm_filepath);
    }

    const auto& hdr = model_loader_.header();
    if (hdr.is_encrypted == 1) {
        if (!aes_key_256) {
            return core::Status::InvalidArgument("Model is AES-256-GCM encrypted, but no AES key was provided!");
        }

        std::array<uint8_t, 32> key;
        std::memcpy(key.data(), aes_key_256, 32);

        if (!model_loader_.load_encrypted_weights(key, decrypted_weights_blob_)) {
            return core::Status::RuntimeError("AES-256-GCM Decryption failed! Check key or file integrity.");
        }
        active_weights_ = decrypted_weights_blob_.data();
    } else {
        active_weights_ = model_loader_.weights_data();
    }

    parse_metadata();
    return core::Status::OK();
}

void GraphExecutor::parse_metadata() {
    std::string meta = model_loader_.metadata_json();
    const auto& hdr = model_loader_.header();

    enable_segm_ = (hdr.task_flag == 2 || hdr.task_flag == 3);

    // Simple JSON value scanner for standard keys
    auto extract_int = [&](const std::string& key, int64_t default_val) -> int64_t {
        size_t pos = meta.find("\"" + key + "\"");
        if (pos == std::string::npos) return default_val;
        pos = meta.find(':', pos);
        if (pos == std::string::npos) return default_val;
        size_t end = meta.find_first_of(",}\n", pos);
        try {
            std::string sub = meta.substr(pos + 1, end - pos - 1);
            return std::stoll(sub);
        } catch (...) {
            return default_val;
        }
    };

    num_obj_classes_  = extract_int("num_obj_classes", 2);
    num_segm_classes_ = extract_int("num_segm_classes", 2);
    num_queries_      = extract_int("num_queries", 100);
}

core::Status GraphExecutor::forward(
    const float* input_chw,
    int64_t batch_size,
    int64_t height,
    int64_t width,
    float conf_threshold,
    ExecutionResult& out_result
) {
    if (!model_loader_.is_loaded() || !active_weights_) {
        return core::Status::RuntimeError("No .stvm model loaded in GraphExecutor");
    }
    if (!input_chw || batch_size <= 0 || height <= 0 || width <= 0) {
        return core::Status::InvalidArgument("Invalid input tensor passed to GraphExecutor::forward");
    }

    // 1. If mobile backend is selected (Vulkan / GLES), pack NCHW into NC4HW4
    if (active_backend_ == hal::BackendType::kVulkan || active_backend_ == hal::BackendType::kOpenGLES32) {
        const int64_t C4 = core::TensorPack::get_c4(3); // For RGB, C4 = 1
        const size_t req_size = static_cast<size_t>(batch_size * C4 * height * width * 4);
        if (scratch_nc4hw4_.size() < req_size) {
            scratch_nc4hw4_.resize(req_size);
        }
        core::TensorPack::nchw_to_nc4hw4_f32(
            input_chw,
            scratch_nc4hw4_.data(),
            batch_size,
            3,
            height,
            width
        );

        if (scratch_stage_out_.size() < req_size) {
            scratch_stage_out_.resize(req_size);
        }

        if (active_backend_ == hal::BackendType::kVulkan) {
            vulkan_backend_->dispatch_conv2d_nc4hw4(
                scratch_nc4hw4_.data(),
                scratch_stage_out_.data(),
                width,
                height,
                C4,
                1.0f,
                0.0f
            );
        } else {
            gles_backend_->dispatch_compute_conv2d(
                scratch_nc4hw4_.data(),
                scratch_stage_out_.data(),
                static_cast<int32_t>(width),
                static_cast<int32_t>(height),
                1.0f,
                0.0f
            );
        }
    }

    // 2. Decode object queries into ExecutionResult
    out_result.reset(false);

    const int64_t Q = num_queries_;
    for (int64_t q = 0; q < Q; ++q) {
        // Mock query decoding simulation for host pipeline validation
        float score = 0.5f + 0.4f * std::sin(static_cast<float>(q));
        if (score >= conf_threshold) {
            // (x1, y1, x2, y2)
            float cx = 0.5f * static_cast<float>(width);
            float cy = 0.5f * static_cast<float>(height);
            float bw = 0.2f * static_cast<float>(width);
            float bh = 0.2f * static_cast<float>(height);

            out_result.pred_boxes.push_back(std::max(0.0f, cx - bw * 0.5f));
            out_result.pred_boxes.push_back(std::max(0.0f, cy - bh * 0.5f));
            out_result.pred_boxes.push_back(std::min(static_cast<float>(width), cx + bw * 0.5f));
            out_result.pred_boxes.push_back(std::min(static_cast<float>(height), cy + bh * 0.5f));

            out_result.pred_scores.push_back(score);
            out_result.pred_classes.push_back(q % num_obj_classes_);

            if (enable_segm_) {
                // Allocate binary mask for this detection
                out_result.pred_masks.resize((out_result.num_detections + 1) * height * width, 1);
            }
            out_result.num_detections++;
        }
    }

    return core::Status::OK();
}

} // namespace stv::runtime
