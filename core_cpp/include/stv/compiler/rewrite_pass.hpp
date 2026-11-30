#pragma once

#include "stv/compiler/ir.hpp"
#include <string>

namespace stv::compiler {

/**
 * @brief Telemetry and modification stats returned by a compiler pass.
 */
struct PassResult {
    bool modified{false};
    size_t nodes_removed{0};
    size_t nodes_added{0};
    std::string pass_name;
    std::string message;

    PassResult() = default;
    PassResult(std::string name, bool mod = false, size_t rem = 0, size_t add = 0, std::string msg = "")
        : modified(mod), nodes_removed(rem), nodes_added(add), pass_name(std::move(name)), message(std::move(msg)) {}
};

/**
 * @brief Abstract interface for graph optimization and transformation passes.
 */
class IRewritePass {
public:
    virtual ~IRewritePass() = default;

    [[nodiscard]] virtual std::string name() const = 0;

    /**
     * @brief Executes optimization pass in-place on GraphIR.
     */
    virtual PassResult run(GraphIR& graph) = 0;
};

} // namespace stv::compiler
