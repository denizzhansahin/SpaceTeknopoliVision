// core_cpp/include/stv/nn/stv_net.hpp
#pragma once

#include "stv/nn/model_config.hpp"
#include "stv/nn/aniso_stem.hpp"
#include "stv/nn/grds_conv.hpp"
#include "stv/nn/rope_2d.hpp"
#include "stv/nn/linear_attention.hpp"
#include "stv/nn/global_transformer.hpp"
#include "stv/nn/bifpn_neck.hpp"
#include "stv/nn/ms_deform_attn.hpp"
#include "stv/nn/deform_decoder.hpp"
#include "stv/nn/dual_heads.hpp"

namespace stv::nn {

/**
 * @brief High-level C++ container header for SpaceTeknopoliVision-Net (STV-Net).
 */
struct STVNetModel {
    STVNetConfig config;

    explicit STVNetModel(const STVNetConfig& cfg) : config(cfg) {}

    static STVNetModel create(const std::string& variant, int64_t num_obj = 2, int64_t num_segm = 2) {
        return STVNetModel(STVNetConfig::get_variant(variant, num_obj, num_segm));
    }
};

} // namespace stv::nn
