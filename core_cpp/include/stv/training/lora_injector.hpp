// core_cpp/include/stv/training/lora_injector.hpp
#pragma once

#include <cmath>
#include <cstdint>
#include <vector>
#include <string>
#include <memory>

#if defined(STV_USE_LIBTORCH) || (defined(__has_include) && __has_include(<torch/torch.h>))
#include <torch/torch.h>
#define STV_HAS_TORCH 1
#endif

namespace stv::training {

/**
 * @brief Pure C++20 CPU LoRA Weight Merging (Inference Zero-Latency Folding):
 * W_final = W_0 + (alpha / r) * (B @ A)
 * 
 * @param w_base Base frozen weight matrix [out_features x in_features]
 * @param lora_a LoRA A matrix [rank x in_features]
 * @param lora_b LoRA B matrix [out_features x rank]
 * @param out_features Number of rows in W_base and B
 * @param in_features Number of columns in W_base and A
 * @param rank LoRA inner bottleneck rank r
 * @param scaling alpha / r
 */
inline void merge_lora_into_weight_cpu(
    float* __restrict w_base,
    const float* __restrict lora_a,
    const float* __restrict lora_b,
    int64_t out_features,
    int64_t in_features,
    int64_t rank,
    float scaling
) noexcept {
    for (int64_t o = 0; o < out_features; ++o) {
        float* w_row = w_base + o * in_features;
        const float* b_row = lora_b + o * rank;
        for (int64_t r = 0; r < rank; ++r) {
            const float b_val = b_row[r] * scaling;
            const float* a_row = lora_a + r * in_features;
            for (int64_t i = 0; i < in_features; ++i) {
                w_row[i] += b_val * a_row[i];
            }
        }
    }
}

/**
 * @brief Pure C++20 CPU LoRA Weight Unmerging (Resume Training Mode):
 * W_0 = W_final - (alpha / r) * (B @ A)
 */
inline void unmerge_lora_from_weight_cpu(
    float* __restrict w_base,
    const float* __restrict lora_a,
    const float* __restrict lora_b,
    int64_t out_features,
    int64_t in_features,
    int64_t rank,
    float scaling
) noexcept {
    merge_lora_into_weight_cpu(w_base, lora_a, lora_b, out_features, in_features, rank, -scaling);
}

// ============================================================================
// LibTorch Implementation (STVLoRALinear)
// ============================================================================
#if defined(STV_HAS_TORCH)

class STVLoRALinearImpl : public torch::nn::Module {
private:
    int64_t in_features_;
    int64_t out_features_;
    int64_t rank_;
    double scaling_;
    bool is_merged_ = false;

    torch::Tensor weight_frozen_;
    torch::Tensor bias_frozen_;
    torch::Tensor lora_A_;
    torch::Tensor lora_B_;

public:
    STVLoRALinearImpl(
        const torch::nn::Linear& base_linear,
        int64_t rank = 8,
        double alpha = 16.0
    ) : in_features_(base_linear->options.in_features()),
        out_features_(base_linear->options.out_features()),
        rank_(rank),
        scaling_(alpha / static_cast<double>(rank)) {

        torch::NoGradGuard no_grad;
        weight_frozen_ = register_parameter(
            "weight_frozen", base_linear->weight.detach().clone(), /*requires_grad=*/false
        );
        if (base_linear->bias.defined()) {
            bias_frozen_ = register_parameter(
                "bias_frozen", base_linear->bias.detach().clone(), /*requires_grad=*/false
            );
        }

        auto opts = weight_frozen_.options();
        lora_A_ = register_parameter("lora_A", torch::empty({rank_, in_features_}, opts), /*requires_grad=*/true);
        lora_B_ = register_parameter("lora_B", torch::zeros({out_features_, rank_}, opts), /*requires_grad=*/true);

        torch::nn::init::kaiming_uniform_(lora_A_, std::sqrt(5.0));
    }

    torch::Tensor forward(const torch::Tensor& x) {
        if (is_merged_) {
            return torch::nn::functional::linear(x, weight_frozen_, bias_frozen_);
        }
        auto base_out = torch::nn::functional::linear(x, weight_frozen_, bias_frozen_);
        auto lora_out = torch::matmul(torch::matmul(x, lora_A_.t()), lora_B_.t()) * scaling_;
        return base_out + lora_out;
    }

    void merge_into_base_weights() {
        if (is_merged_) return;
        torch::NoGradGuard no_grad;
        auto delta_w = torch::matmul(lora_B_, lora_A_) * scaling_;
        weight_frozen_.add_(delta_w);
        is_merged_ = true;
    }

    void unmerge_weights() {
        if (!is_merged_) return;
        torch::NoGradGuard no_grad;
        auto delta_w = torch::matmul(lora_B_, lora_A_) * scaling_;
        weight_frozen_.sub_(delta_w);
        is_merged_ = false;
    }

    bool is_merged() const noexcept { return is_merged_; }
    int64_t rank() const noexcept { return rank_; }
    double scaling() const noexcept { return scaling_; }
};
TORCH_MODULE(STVLoRALinear);

#endif // STV_HAS_TORCH

} // namespace stv::training
