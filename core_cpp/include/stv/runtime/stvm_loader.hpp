// core_cpp/include/stv/runtime/stvm_loader.hpp
#pragma once

#include "stv/runtime/stvm_format.hpp"
#include <string>
#include <vector>
#include <memory>

namespace stv::runtime {

class STVMModelLoader {
public:
    STVMModelLoader();
    ~STVMModelLoader();

    bool load_from_file_mmap(const std::string& filepath);
    void unload();

    bool is_loaded() const noexcept { return mapped_ptr_ != nullptr; }
    const STVMHeader& header() const noexcept { return header_; }
    const uint8_t* weights_data() const noexcept { return weights_ptr_; }
    size_t weights_size() const noexcept { return header_.weights_size; }
    bool load_encrypted_weights(
        const std::array<uint8_t, 32>& key,
        std::vector<uint8_t>& out_decrypted_weights
    ) const;

    std::string metadata_json() const;
    std::string graph_json() const;

private:
    int fd_ = -1;
#ifdef _WIN32
    void* win_file_handle_ = nullptr;
    void* win_map_handle_ = nullptr;
#endif
    size_t mapped_size_ = 0;
    void* mapped_ptr_ = nullptr;
    const uint8_t* weights_ptr_ = nullptr;
    STVMHeader header_;
};

class STVMModelWriter {
public:
    static bool write_stvm_file(
        const std::string& filepath,
        const std::string& metadata_json,
        const std::string& graph_json,
        const uint8_t* weights_blob,
        size_t weights_size,
        uint32_t task_flag = 3,
        uint32_t precision_flag = 1,
        bool is_encrypted = false
    );

    static bool write_encrypted_stvm_file(
        const std::string& filepath,
        const std::string& metadata_json,
        const std::string& graph_json,
        const uint8_t* raw_weights,
        size_t raw_weights_size,
        const std::array<uint8_t, 32>& key,
        const std::array<uint8_t, 12>& iv,
        uint32_t task_flag = 3,
        uint32_t precision_flag = 1
    );
};

} // namespace stv::runtime
