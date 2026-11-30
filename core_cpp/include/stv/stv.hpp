#ifndef STV_HPP
#define STV_HPP

/**
 * ==============================================================================
 * SpaceTeknopoliVision (STV) — Master C++20 Platform Umbrella Header
 * ==============================================================================
 * High-performance, zero-external-dependency, hardware-accelerated computer vision
 * and hybrid neuro-transformer inference engine.
 *
 * Unifies all 16 platform subsystems:
 *  1. stv::core       - Memory Allocator, Tensor, TensorPack, Status, Version & ABI
 *  2. stv::cv         - 42 STV-CV Native Classical Computer Vision Modules
 *  3. stv::imaging    - Fused ISP, Contours, Polygon Rasterizer
 *  4. stv::hal        - CPU SIMD, Mobile Vulkan, OpenGL ES 3.2, CUDA/cuDNN
 *  5. stv::runtime    - STVM Container Format, AES-256-GCM Encryption, Graph Executor
 *  6. stv::stream     - Lock-Free Triple Buffer, Stream Capturer, Overlay Renderer
 *  7. stv::tracker    - Kalman-LapJV Multi-Object Tracker, Optical Flow
 *  8. stv::nn         - Winograd Conv, Evidential Uncertainty
 *  9. stv::vision     - Universal Task Contracts (Detection, Depth, Anomaly, OCR, Video)
 * 10. stv::geometry3d - Pinhole Camera, Brown-Conrady, SE(3), PnP, DLT Triangulation, Stereo
 * 11. stv::compiler   - GraphIR, Constant Folding, Dead Code Elimination, Fusion Passes
 * 12. stv::security   - HMAC-SHA256 Model Provenance Signer & Verifier, Parser Fuzzer
 * 13. stv::telemetry  - Zero-Heap BoundedTelemetrySink, Latency Percentiles, Privacy Scrubber
 * ==============================================================================
 */

// ABI and Symbol Visibility
#if defined(_WIN32) || defined(__CYGWIN__)
  #if defined(STV_BUILD_SHARED)
    #define STV_API __declspec(dllexport)
  #elif defined(STV_USE_SHARED)
    #define STV_API __declspec(dllimport)
  #else
    #define STV_API
  #endif
  #define STV_LOCAL
#else
  #if defined(__GNUC__) && __GNUC__ >= 4
    #define STV_API __attribute__ ((visibility ("default")))
    #define STV_LOCAL  __attribute__ ((visibility ("hidden")))
  #else
    #define STV_API
    #define STV_LOCAL
  #endif
#endif

// 1. Core Architecture & Memory
#include "stv/core/version.hpp"
#include "stv/core/status.hpp"
#include "stv/core/allocator.hpp"
#include "stv/core/tensor.hpp"
#include "stv/core/tensor_pack.hpp"
#include "stv/core/dlpack_bridge.hpp"
#include "stv/core/memory_gatekeeper.hpp"
#include "stv/core/numerical_stability.hpp"

// 2. 42 Native Classical Computer Vision Modules
#include "stv/cv/stv_cv.hpp"

// 3. Imaging, Contours & ISP
#include "stv/imaging/fused_isp.hpp"
#include "stv/imaging/polygon_rasterizer.hpp"
#include "stv/imaging/contour_extractor.hpp"

// 4. Hardware Abstraction Layer (HAL)
#include "stv/hal/device_context.hpp"
#include "stv/hal/cpu_simd_ops.hpp"

// 5. Runtime & Serialization
#include "stv/runtime/stvm_format.hpp"
#include "stv/runtime/stvm_loader.hpp"
#include "stv/runtime/stvm_crypto.hpp"
#include "stv/runtime/graph_executor.hpp"

// 6. Streaming & Visualization
#include "stv/stream/stream_capturer.hpp"
#include "stv/stream/overlay_renderer.hpp"

// 7. Tracking & Motion
#include "stv/tracker/kalman_lapjv_tracker.hpp"
#include "stv/tracker/optical_flow_lk.hpp"

// 8. Neural Network Primitives
#include "stv/nn/winograd_conv3x3.hpp"
#include "stv/nn/evidential_uncertainty.hpp"

// 9. Universal Task & Output Contracts
#include "stv/vision/tasks.hpp"
#include "stv/vision/tasks/task_capabilities.hpp"
#include "stv/vision/tasks/task_contracts.hpp"

// 10. 3D Geometry & Camera Calibration
#include "stv/geometry3d/camera_intrinsics.hpp"
#include "stv/geometry3d/se3.hpp"
#include "stv/geometry3d/pnp_solver.hpp"
#include "stv/geometry3d/triangulation.hpp"
#include "stv/geometry3d/stereo_rectification.hpp"

// 11. Graph Compiler & Optimization Passes
#include "stv/compiler/ir.hpp"
#include "stv/compiler/rewrite_pass.hpp"
#include "stv/compiler/dead_code_elimination.hpp"
#include "stv/compiler/constant_fold.hpp"
#include "stv/compiler/shape_profiles.hpp"

// 12. Security & Model Provenance
#include "stv/security/model_signature.hpp"
#include "stv/security/parser_fuzzer.hpp"

// 13. Production Telemetry & Privacy
#include "stv/telemetry/telemetry_sink.hpp"
#include "stv/telemetry/node_telemetry.hpp"

// 14. Temporal & Spatial Memory Subsystem (Planlama-21)
#include "stv/memory/temporal_memory_contracts.hpp"
#include "stv/memory/temporal_feature_cache.hpp"
#include "stv/memory/temporal_state_cache.hpp"
#include "stv/memory/spatial_entity_memory.hpp"
#include "stv/memory/memory_coordinator.hpp"

namespace stv {

/**
 * High-level C++ convenience entrypoint for platform initialization and verification.
 */
inline constexpr const char* version() noexcept {
    return core::STV_VERSION_STRING;
}

inline constexpr const char* codename() noexcept {
    return core::STV_PLAN18_CODENAME;
}

inline constexpr core::BuildInfo build_info() noexcept {
    return core::get_build_info();
}

} // namespace stv

#endif // STV_HPP
