// core_cpp/src/runtime/stvm_serializer.cpp
#include "stv/runtime/stvm_loader.hpp"
#include "stv/runtime/stvm_crypto.hpp"

#include <fstream>
#include <iostream>
#include <cstring>
#include <vector>

#if defined(__linux__) || defined(__APPLE__)
    #include <sys/mman.h>
    #include <fcntl.h>
    #include <unistd.h>
#elif defined(_WIN32)
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
#endif

namespace stv::runtime {

STVMModelLoader::STVMModelLoader() = default;

STVMModelLoader::~STVMModelLoader() {
    unload();
}

bool STVMModelLoader::load_from_file_mmap(const std::string& filepath) {
#if defined(__linux__) || defined(__APPLE__) || defined(_WIN32)
    unload();

#if defined(__linux__) || defined(__APPLE__)
    fd_ = open(filepath.c_str(), O_RDONLY);
    if (fd_ < 0) return false;

    off_t file_size = lseek(fd_, 0, SEEK_END);
    if (file_size < static_cast<off_t>(sizeof(STVMHeader))) {
        close(fd_);
        fd_ = -1;
        return false;
    }
    mapped_size_ = static_cast<size_t>(file_size);

    mapped_ptr_ = mmap(nullptr, mapped_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (mapped_ptr_ == MAP_FAILED) {
        mapped_ptr_ = nullptr;
        close(fd_);
        fd_ = -1;
        return false;
    }
#elif defined(_WIN32)
    HANDLE hFile = CreateFileA(
        filepath.c_str(),
        GENERIC_READ,
        FILE_SHARE_READ | FILE_SHARE_DELETE,
        nullptr,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL,
        nullptr
    );
    if (hFile == INVALID_HANDLE_VALUE) return false;

    LARGE_INTEGER li_size{};
    if (!GetFileSizeEx(hFile, &li_size) || li_size.QuadPart < static_cast<LONGLONG>(sizeof(STVMHeader))) {
        CloseHandle(hFile);
        return false;
    }
    mapped_size_ = static_cast<size_t>(li_size.QuadPart);

    HANDLE hMap = CreateFileMappingA(hFile, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!hMap) {
        CloseHandle(hFile);
        mapped_size_ = 0;
        return false;
    }

    void* ptr = MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
    if (!ptr) {
        CloseHandle(hMap);
        CloseHandle(hFile);
        mapped_size_ = 0;
        return false;
    }

    win_file_handle_ = hFile;
    win_map_handle_ = hMap;
    mapped_ptr_ = ptr;
#endif

    const auto* hdr = static_cast<const STVMHeader*>(mapped_ptr_);
    if (hdr->magic_number != 0x5354564D) { // "STVM"
        unload();
        return false;
    }

    header_ = *hdr;

    // Supported major version check (v1.x supported)
    if (header_.version_major != 1) {
        unload();
        return false;
    }

    // Metadata bounds & overflow check
    if (header_.metadata_size > 0) {
        if (header_.metadata_offset > mapped_size_ ||
            header_.metadata_size > mapped_size_ ||
            header_.metadata_offset + header_.metadata_size > mapped_size_ ||
            header_.metadata_offset + header_.metadata_size < header_.metadata_offset) {
            unload();
            return false;
        }
    }

    // Graph bounds & overflow check
    if (header_.graph_size > 0) {
        if (header_.graph_offset > mapped_size_ ||
            header_.graph_size > mapped_size_ ||
            header_.graph_offset + header_.graph_size > mapped_size_ ||
            header_.graph_offset + header_.graph_size < header_.graph_offset) {
            unload();
            return false;
        }
    }

    // Weights bounds & overflow check
    if (header_.weights_size > 0) {
        if (header_.weights_offset > mapped_size_ ||
            header_.weights_size > mapped_size_ ||
            header_.weights_offset + header_.weights_size > mapped_size_ ||
            header_.weights_offset + header_.weights_size < header_.weights_offset) {
            unload();
            return false;
        }
    }

    weights_ptr_ = static_cast<const uint8_t*>(mapped_ptr_) + header_.weights_offset;
    return true;
#else
    return false;
#endif
}

void STVMModelLoader::unload() {
#if defined(__linux__) || defined(__APPLE__)
    if (mapped_ptr_ && mapped_ptr_ != MAP_FAILED) {
        munmap(mapped_ptr_, mapped_size_);
        mapped_ptr_ = nullptr;
    }
    if (fd_ >= 0) {
        close(fd_);
        fd_ = -1;
    }
    mapped_size_ = 0;
    weights_ptr_ = nullptr;
#elif defined(_WIN32)
    if (mapped_ptr_) {
        UnmapViewOfFile(mapped_ptr_);
        mapped_ptr_ = nullptr;
    }
    if (win_map_handle_) {
        CloseHandle(static_cast<HANDLE>(win_map_handle_));
        win_map_handle_ = nullptr;
    }
    if (win_file_handle_) {
        CloseHandle(static_cast<HANDLE>(win_file_handle_));
        win_file_handle_ = nullptr;
    }
    mapped_size_ = 0;
    weights_ptr_ = nullptr;
#endif
}

std::string STVMModelLoader::metadata_json() const {
    if (!mapped_ptr_ || header_.metadata_size == 0) return "{}";
    if (header_.metadata_offset + header_.metadata_size > mapped_size_) return "{}";
    const char* meta_start = static_cast<const char*>(mapped_ptr_) + header_.metadata_offset;
    return std::string(meta_start, header_.metadata_size);
}

std::string STVMModelLoader::graph_json() const {
    if (!mapped_ptr_ || header_.graph_size == 0) return "[]";
    if (header_.graph_offset + header_.graph_size > mapped_size_) return "[]";
    const char* graph_start = static_cast<const char*>(mapped_ptr_) + header_.graph_offset;
    return std::string(graph_start, header_.graph_size);
}

bool STVMModelLoader::load_encrypted_weights(
    const std::array<uint8_t, 32>& key,
    std::vector<uint8_t>& out_decrypted_weights
) const {
    if (!mapped_ptr_ || !weights_ptr_ || header_.weights_size == 0) return false;

    if (header_.is_encrypted == 0) {
        // Plaintext fallback
        out_decrypted_weights.assign(weights_ptr_, weights_ptr_ + header_.weights_size);
        return true;
    }

    auto status = STVMCrypto::decrypt_gcm(
        weights_ptr_,
        header_.weights_size,
        key,
        header_.gcm_iv,
        header_.gcm_tag,
        out_decrypted_weights
    );

    return status.is_ok();
}

bool STVMModelWriter::write_stvm_file(
    const std::string& filepath,
    const std::string& metadata_json,
    const std::string& graph_json,
    const uint8_t* weights_blob,
    size_t weights_size,
    uint32_t task_flag,
    uint32_t precision_flag,
    bool is_encrypted
) {
    std::ofstream out(filepath, std::ios::binary);
    if (!out.is_open()) return false;

    STVMHeader hdr;
    hdr.magic_number   = 0x5354564D;
    hdr.version_major  = 1;
    hdr.version_minor  = 0;
    hdr.task_flag      = task_flag;
    hdr.precision_flag = precision_flag;
    hdr.is_encrypted   = is_encrypted ? 1 : 0;

    // Calculate offsets with 64-byte alignment
    hdr.metadata_offset = sizeof(STVMHeader); // 128 bytes
    hdr.metadata_size   = metadata_json.size();

    // 64-byte align graph offset
    size_t curr_pos = hdr.metadata_offset + hdr.metadata_size;
    size_t aligned_graph = (curr_pos + 63) & ~size_t(63);
    hdr.graph_offset    = aligned_graph;
    hdr.graph_size      = graph_json.size();

    // 64-byte align weights offset
    curr_pos = hdr.graph_offset + hdr.graph_size;
    size_t aligned_weights = (curr_pos + 63) & ~size_t(63);
    hdr.weights_offset  = aligned_weights;
    hdr.weights_size    = weights_size;

    // 1. Write Header (128 bytes)
    out.write(reinterpret_cast<const char*>(&hdr), sizeof(STVMHeader));

    // 2. Write Metadata JSON
    out.write(metadata_json.data(), metadata_json.size());

    // 3. Padding to aligned_graph
    size_t pad1 = aligned_graph - (hdr.metadata_offset + hdr.metadata_size);
    if (pad1 > 0) {
        std::vector<char> zeros(pad1, 0);
        out.write(zeros.data(), pad1);
    }

    // 4. Write Graph JSON
    out.write(graph_json.data(), graph_json.size());

    // 5. Padding to aligned_weights
    size_t pad2 = aligned_weights - (hdr.graph_offset + hdr.graph_size);
    if (pad2 > 0) {
        std::vector<char> zeros(pad2, 0);
        out.write(zeros.data(), pad2);
    }

    // 6. Write 64-byte aligned weights blob
    if (weights_blob && weights_size > 0) {
        out.write(reinterpret_cast<const char*>(weights_blob), weights_size);
    }

    out.close();
    return true;
}

bool STVMModelWriter::write_encrypted_stvm_file(
    const std::string& filepath,
    const std::string& metadata_json,
    const std::string& graph_json,
    const uint8_t* raw_weights,
    size_t raw_weights_size,
    const std::array<uint8_t, 32>& key,
    const std::array<uint8_t, 12>& iv,
    uint32_t task_flag,
    uint32_t precision_flag
) {
    std::vector<uint8_t> ciphertext;
    std::array<uint8_t, 16> tag;

    auto status = STVMCrypto::encrypt_gcm(
        raw_weights,
        raw_weights_size,
        key,
        iv,
        ciphertext,
        tag
    );
    if (!status.is_ok()) return false;

    std::ofstream out(filepath, std::ios::binary);
    if (!out.is_open()) return false;

    STVMHeader hdr;
    hdr.magic_number   = 0x5354564D;
    hdr.version_major  = 1;
    hdr.version_minor  = 0;
    hdr.task_flag      = task_flag;
    hdr.precision_flag = precision_flag;
    hdr.is_encrypted   = 1;
    hdr.gcm_iv         = iv;
    hdr.gcm_tag        = tag;

    hdr.metadata_offset = sizeof(STVMHeader);
    hdr.metadata_size   = metadata_json.size();

    size_t curr_pos = hdr.metadata_offset + hdr.metadata_size;
    size_t aligned_graph = (curr_pos + 63) & ~size_t(63);
    hdr.graph_offset    = aligned_graph;
    hdr.graph_size      = graph_json.size();

    curr_pos = hdr.graph_offset + hdr.graph_size;
    size_t aligned_weights = (curr_pos + 63) & ~size_t(63);
    hdr.weights_offset  = aligned_weights;
    hdr.weights_size    = ciphertext.size();

    // 1. Write Header
    out.write(reinterpret_cast<const char*>(&hdr), sizeof(STVMHeader));

    // 2. Write Metadata JSON
    out.write(metadata_json.data(), metadata_json.size());

    // 3. Pad to graph
    size_t pad1 = aligned_graph - (hdr.metadata_offset + hdr.metadata_size);
    if (pad1 > 0) {
        std::vector<char> zeros(pad1, 0);
        out.write(zeros.data(), pad1);
    }

    // 4. Write Graph JSON
    out.write(graph_json.data(), graph_json.size());

    // 5. Pad to weights
    size_t pad2 = aligned_weights - (hdr.graph_offset + hdr.graph_size);
    if (pad2 > 0) {
        std::vector<char> zeros(pad2, 0);
        out.write(zeros.data(), pad2);
    }

    // 6. Write Ciphertext
    if (!ciphertext.empty()) {
        out.write(reinterpret_cast<const char*>(ciphertext.data()), ciphertext.size());
    }

    out.close();
    return true;
}

} // namespace stv::runtime
