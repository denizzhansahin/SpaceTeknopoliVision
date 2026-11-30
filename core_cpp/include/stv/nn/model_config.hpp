// core_cpp/include/stv/nn/model_config.hpp
#pragma once

#include <string>
#include <vector>
#include <cmath>
#include <cstdint>
#include <algorithm>

namespace stv::nn {

struct STVNetConfig {
    std::string variant = "nano";

    // Dynamic Class Counts (Configurable at runtime)
    int64_t num_obj_classes = 2;       // e.g., mahonya, snail (or unlimited N)
    int64_t num_segm_classes = 2;      // e.g., diseased_leaf, healthy_leaf
    bool enable_segm = true;

    // Compound Scaling Multipliers
    double width_mult = 0.25;          // alpha
    double depth_mult = 0.34;          // beta

    // Neck and Mask Prototype Channels
    int64_t neck_channels = 64;        // C_neck (d_model in Transformer & BiFPN)
    int64_t proto_channels = 16;       // C_proto in High-Res Mask Space
    int64_t dyn_conv_channels = 8;     // C_dyn hidden channels in dynamic mask conv

    // Decoder & Query Settings
    int64_t num_queries = 100;         // Q object queries
    int64_t decoder_depth = 2;         // D_dec layers
    int64_t num_deform_heads = 4;      // M attention heads
    int64_t num_deform_points = 4;     // K sampling points per head per level

    // DropPath
    double drop_path_rate = 0.05;

    // Base Channels: [64, 128, 256, 512, 512]
    // Base Depths:   [2, 2, 4, 2] (20% shallower)
    std::vector<int64_t> channels;
    std::vector<int64_t> depths;

    void apply_scaling() {
        const std::vector<int64_t> base_c = {64, 128, 256, 512, 512};
        const std::vector<int64_t> base_d = {2, 2, 4, 2};

        channels.resize(base_c.size());
        for (size_t i = 0; i < base_c.size(); ++i) {
            // C_k = 16 * max(1, floor((alpha * C_base[k] + 8) / 16))
            int64_t c = 16 * std::max<int64_t>(1, static_cast<int64_t>(std::floor((width_mult * base_c[i] + 8.0) / 16.0)));
            channels[i] = c;
        }

        depths.resize(base_d.size());
        for (size_t i = 0; i < base_d.size(); ++i) {
            // L_k = max(1, floor(beta * L_base[k] + 0.5))
            int64_t d = std::max<int64_t>(1, static_cast<int64_t>(std::floor(depth_mult * base_d[i] + 0.5)));
            depths[i] = d;
        }
    }

    static STVNetConfig get_variant(
        const std::string& variant_name,
        int64_t num_obj = 2,
        int64_t num_segm = 2,
        bool segm = true
    ) {
        STVNetConfig cfg;
        cfg.variant = variant_name;
        cfg.num_obj_classes = num_obj;
        cfg.num_segm_classes = num_segm;
        cfg.enable_segm = segm;

        // 1. Compact Base Variants (Default)
        if (variant_name == "nano" || variant_name == "n" || variant_name == "nano_base") {
            cfg.width_mult = 0.25; cfg.depth_mult = 0.34;
            cfg.neck_channels = 64; cfg.proto_channels = 16;
            cfg.num_queries = 100; cfg.decoder_depth = 2; cfg.num_deform_heads = 4;
        } else if (variant_name == "micro" || variant_name == "micro_base") {
            cfg.width_mult = 0.375; cfg.depth_mult = 0.50;
            cfg.neck_channels = 96; cfg.proto_channels = 24;
            cfg.num_queries = 150; cfg.decoder_depth = 3; cfg.num_deform_heads = 4;
        } else if (variant_name == "small" || variant_name == "s" || variant_name == "small_base") {
            cfg.width_mult = 0.50; cfg.depth_mult = 0.67;
            cfg.neck_channels = 128; cfg.proto_channels = 32;
            cfg.num_queries = 300; cfg.decoder_depth = 4; cfg.num_deform_heads = 8;
        } else if (variant_name == "medium" || variant_name == "m" || variant_name == "medium_base") {
            cfg.width_mult = 0.75; cfg.depth_mult = 1.00;
            cfg.neck_channels = 192; cfg.proto_channels = 32;
            cfg.num_queries = 300; cfg.decoder_depth = 6; cfg.num_deform_heads = 8;
        } else if (variant_name == "large" || variant_name == "l" || variant_name == "large_base") {
            cfg.width_mult = 1.00; cfg.depth_mult = 1.00;
            cfg.neck_channels = 256; cfg.proto_channels = 48;
            cfg.num_queries = 300; cfg.decoder_depth = 6; cfg.num_deform_heads = 8;
        } else if (variant_name == "xlarge" || variant_name == "x" || variant_name == "xlarge_base") {
            cfg.width_mult = 1.25; cfg.depth_mult = 1.34;
            cfg.neck_channels = 320; cfg.proto_channels = 64;
            cfg.num_queries = 500; cfg.decoder_depth = 6; cfg.num_deform_heads = 8;
        }
        // 2. Plus Variants (Only if explicitly specified with + or _plus)
        else if (variant_name == "nano_plus" || variant_name == "nano+" || variant_name == "n+") {
            cfg.width_mult = 0.28; cfg.depth_mult = 0.34;
            cfg.neck_channels = 80; cfg.proto_channels = 16;
            cfg.num_queries = 100; cfg.decoder_depth = 3; cfg.num_deform_heads = 4;
        } else if (variant_name == "micro_plus" || variant_name == "micro+") {
            cfg.width_mult = 0.42; cfg.depth_mult = 0.60;
            cfg.neck_channels = 112; cfg.proto_channels = 28;
            cfg.num_queries = 150; cfg.decoder_depth = 4; cfg.num_deform_heads = 4;
        } else if (variant_name == "small_plus" || variant_name == "small+" || variant_name == "s+") {
            cfg.width_mult = 0.55; cfg.depth_mult = 0.75;
            cfg.neck_channels = 144; cfg.proto_channels = 36;
            cfg.num_queries = 300; cfg.decoder_depth = 5; cfg.num_deform_heads = 8;
        } else if (variant_name == "medium_plus" || variant_name == "medium+" || variant_name == "m+") {
            cfg.width_mult = 0.83; cfg.depth_mult = 1.14;
            cfg.neck_channels = 224; cfg.proto_channels = 40;
            cfg.num_queries = 300; cfg.decoder_depth = 7; cfg.num_deform_heads = 8;
        } else if (variant_name == "large_plus" || variant_name == "large+" || variant_name == "l+") {
            cfg.width_mult = 1.10; cfg.depth_mult = 1.20;
            cfg.neck_channels = 288; cfg.proto_channels = 56;
            cfg.num_queries = 300; cfg.decoder_depth = 7; cfg.num_deform_heads = 8;
        } else if (variant_name == "xlarge_plus" || variant_name == "xlarge+" || variant_name == "x+") {
            cfg.width_mult = 1.38; cfg.depth_mult = 1.55;
            cfg.neck_channels = 368; cfg.proto_channels = 72;
            cfg.num_queries = 500; cfg.decoder_depth = 7; cfg.num_deform_heads = 8;
        }
        cfg.apply_scaling();
        return cfg;
    }
};

} // namespace stv::nn
