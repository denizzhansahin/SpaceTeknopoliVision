#pragma once

#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>
#include <functional>
#include "stv/vision/contracts/status.hpp"
#include "stv/vision/graph/operator_descriptor.hpp"
#include "stv/vision/graph/stream_context.hpp"

namespace stv::vision::graph {

/**
 * Execution context carrying frame ID, timestamp, stream ID, preallocated scratch arena,
 * and optional stateful StreamContext.
 */
struct OpContext {
    uint64_t frame_id{0};
    int64_t timestamp_ns{0};
    uint64_t stream_id{0};
    void* scratch_data{nullptr};
    size_t scratch_bytes{0};
    StreamContext* stream_ctx{nullptr};
};

/**
 * Telemetry and timing recorded for an individual node execution.
 * Sensitive tensor values are strictly excluded from telemetry.
 */
struct NodeExecutionStats {
    std::string node_id;
    std::string stable_id;
    int64_t start_time_ns{0};
    int64_t end_time_ns{0};
    double duration_ms{0.0};
    size_t scratch_bytes_used{0};
    bool success{true};
    bool used_fallback{false};
    std::string fallback_reason;
    std::string device{"cpu"};
    std::string error_message;
};

/**
 * VisionNode represents an executable graph node bound to an OperatorDescriptor,
 * with explicit DAG input dependencies and optional fallback execution.
 */
class VisionNode {
public:
    VisionNode(
        std::string id,
        OperatorDescriptor desc,
        std::function<Status(const OpContext&)> fn = nullptr,
        std::vector<std::string> inputs = {},
        std::function<Status(const OpContext&)> fallback_fn = nullptr
    )
        : node_id_(std::move(id)),
          descriptor_(desc),
          execute_fn_(std::move(fn)),
          inputs_(std::move(inputs)),
          fallback_fn_(std::move(fallback_fn)) {}

    virtual ~VisionNode() = default;

    [[nodiscard]] const std::string& node_id() const noexcept {
        return node_id_;
    }

    [[nodiscard]] const OperatorDescriptor& descriptor() const noexcept {
        return descriptor_;
    }

    [[nodiscard]] const std::vector<std::string>& inputs() const noexcept {
        return inputs_;
    }

    void add_input(std::string input_node_id) {
        inputs_.push_back(std::move(input_node_id));
    }

    [[nodiscard]] bool has_fallback() const noexcept {
        return fallback_fn_ != nullptr ||
               (descriptor_.fallback_operator_id != nullptr && descriptor_.fallback_operator_id[0] != '\0');
    }

    void set_fallback(std::function<Status(const OpContext&)> fallback_fn) {
        fallback_fn_ = std::move(fallback_fn);
    }

    [[nodiscard]] virtual Status run(const OpContext& ctx) const {
        if (!execute_fn_) {
            return Status::InternalError("VisionNode execution function is not set");
        }
        return execute_fn_(ctx);
    }

    [[nodiscard]] virtual Status run_fallback(const OpContext& ctx) const {
        if (!fallback_fn_) {
            return Status::InternalError("No fallback execution function provided");
        }
        return fallback_fn_(ctx);
    }

private:
    std::string node_id_;
    OperatorDescriptor descriptor_;
    std::function<Status(const OpContext&)> execute_fn_;
    std::vector<std::string> inputs_;
    std::function<Status(const OpContext&)> fallback_fn_;
};

} // namespace stv::vision::graph
