// core_cpp/src/core/dlpack_bridge.cpp
#include "stv/core/dlpack_bridge.hpp"
#include <vector>
#include <iostream>

namespace stv::core {

struct DLPackContainer {
    DLManagedTensor managed_tensor;
    STVTensor tensor_holder;
    std::vector<int64_t> shape_holder;
    std::vector<int64_t> strides_holder;
};

static void dlpack_deleter(DLManagedTensor* self) {
    if (!self) return;
    auto* container = static_cast<DLPackContainer*>(self->manager_ctx);
    delete container;
}

DLDataType DLPackBridge::map_to_dlpack_dtype(DataType dtype) {
    DLDataType dl_type{};
    dl_type.lanes = 1;
    switch (dtype) {
        case DataType::kFloat32:
            dl_type.code = kDLFloat;
            dl_type.bits = 32;
            break;
        case DataType::kFloat16:
            dl_type.code = kDLFloat;
            dl_type.bits = 16;
            break;
        case DataType::kUInt8:
            dl_type.code = kDLUInt;
            dl_type.bits = 8;
            break;
        case DataType::kInt32:
            dl_type.code = kDLInt;
            dl_type.bits = 32;
            break;
        case DataType::kInt8:
            dl_type.code = kDLInt;
            dl_type.bits = 8;
            break;
    }
    return dl_type;
}

DataType DLPackBridge::map_from_dlpack_dtype(DLDataType dtype) {
    if (dtype.code == kDLFloat && dtype.bits == 32) return DataType::kFloat32;
    if (dtype.code == kDLFloat && dtype.bits == 16) return DataType::kFloat16;
    if (dtype.code == kDLUInt  && dtype.bits == 8)  return DataType::kUInt8;
    if (dtype.code == kDLInt   && dtype.bits == 32) return DataType::kInt32;
    if (dtype.code == kDLInt   && dtype.bits == 8)  return DataType::kInt8;
    return DataType::kFloat32;
}

DLManagedTensor* DLPackBridge::to_dlpack(const STVTensor& tensor) {
    auto* container = new DLPackContainer();
    container->tensor_holder = tensor; // shared_ptr sayacını artırır (Belleği canlı tutar)
    container->shape_holder = tensor.shape();
    container->strides_holder = tensor.strides();

    DLTensor& dl = container->managed_tensor.dl_tensor;
    dl.data = const_cast<void*>(tensor.raw_data());
    dl.device = DLDevice{kDLCPU, 0};
    dl.ndim = static_cast<int32_t>(container->shape_holder.size());
    dl.dtype = map_to_dlpack_dtype(tensor.dtype());
    dl.shape = container->shape_holder.data();
    dl.strides = container->strides_holder.data();
    dl.byte_offset = 0;

    container->managed_tensor.manager_ctx = container;
    container->managed_tensor.deleter = dlpack_deleter;

    return &container->managed_tensor;
}

STVTensor DLPackBridge::from_dlpack(DLManagedTensor* dl_managed_tensor) {
    if (!dl_managed_tensor) return STVTensor();

    const DLTensor& dl = dl_managed_tensor->dl_tensor;
    std::vector<int64_t> shape(dl.shape, dl.shape + dl.ndim);
    std::vector<int64_t> strides;
    if (dl.strides) {
        strides.assign(dl.strides, dl.strides + dl.ndim);
    }

    DataType dtype = map_from_dlpack_dtype(dl.dtype);
    uint8_t* base_ptr = static_cast<uint8_t*>(dl.data) + dl.byte_offset;

    // Dışarıdan gelen tensörü sıfır kopyayla sarmala ve STVTensor yok edildiğinde deleter'ı çağır
    auto custom_del = [dl_managed_tensor](void*) {
        if (dl_managed_tensor && dl_managed_tensor->deleter) {
            dl_managed_tensor->deleter(dl_managed_tensor);
        }
    };

    STVTensor t = STVTensor::from_blob(base_ptr, shape, dtype, MemoryLayout::kNCHW, strides, custom_del);
    return t;
}

} // namespace stv::core
