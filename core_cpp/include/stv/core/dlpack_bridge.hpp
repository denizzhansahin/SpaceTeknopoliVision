// core_cpp/include/stv/core/dlpack_bridge.hpp
#pragma once

#include <cstdint>
#include <cstddef>
#include "stv/core/tensor.hpp"

// Standart DLPack C Arayüzü (Harici kütüphane bağımlılığı olmadan yerleşik)
#ifndef DLPACK_H_
#define DLPACK_H_

extern "C" {

typedef enum {
    kDLCPU = 1,
    kDLCUDA = 2,
    kDLCUDAHost = 3,
    kDLOpenCL = 4,
    kDLVulkan = 7,
    kDLMetal = 8,
    kDLVPI = 9,
    kDLROCM = 10,
} DLDeviceType;

typedef struct {
    DLDeviceType device_type;
    int32_t device_id;
} DLDevice;

typedef enum {
    kDLInt = 0U,
    kDLUInt = 1U,
    kDLFloat = 2U,
    kDLOpaqueHandle = 3U,
    kDLBfloat = 4U,
    kDLComplex = 5U,
} DLDataTypeCode;

typedef struct {
    uint8_t code;
    uint8_t bits;
    uint16_t lanes;
} DLDataType;

typedef struct {
    void* data;
    DLDevice device;
    int32_t ndim;
    DLDataType dtype;
    int64_t* shape;
    int64_t* strides;
    uint64_t byte_offset;
} DLTensor;

typedef struct DLManagedTensor {
    DLTensor dl_tensor;
    void* manager_ctx;
    void (*deleter)(struct DLManagedTensor* self);
} DLManagedTensor;

} // extern "C"

#endif // DLPACK_H_

namespace stv::core {

class DLPackBridge {
public:
    // STVTensor nesnesini sıfır kopyalı standart DLManagedTensor yapısına dönüştürür
    static DLManagedTensor* to_dlpack(const STVTensor& tensor);

    // DLManagedTensor yapısından sıfır kopyalı STVTensor oluşturur
    static STVTensor from_dlpack(DLManagedTensor* dl_managed_tensor);

private:
    static DLDataType map_to_dlpack_dtype(DataType dtype);
    static DataType map_from_dlpack_dtype(DLDataType dtype);
};

} // namespace stv::core
