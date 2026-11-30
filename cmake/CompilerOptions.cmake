# cmake/CompilerOptions.cmake
# SpaceTeknopoliVision C++20 Compiler Options and SIMD flags

# C++20 Standard
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Common compiler warnings and optimizations
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|AppleClang|GNU")
    add_compile_options(
        -Wall
        -Wextra
        -Wpedantic
        -Wshadow
        -Wnon-virtual-dtor
        -Wno-unused-parameter
    )
    
    # Release optimizations
    if(CMAKE_BUILD_TYPE STREQUAL "Release" OR NOT CMAKE_BUILD_TYPE)
        add_compile_options(-O3 -fstrict-aliasing)
    endif()

    # Architecture specific SIMD options
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
        message(STATUS "[STV-Build] Target Architecture: ARM64 (${CMAKE_SYSTEM_PROCESSOR})")
        if(APPLE)
            message(STATUS "[STV-Build] Apple Silicon Architecture Detected")
        else()
            add_compile_options(-march=armv8.2-a+fp16+dotprod)
        endif()
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
        message(STATUS "[STV-Build] Target Architecture: x86_64 (${CMAKE_SYSTEM_PROCESSOR})")
        if(NOT MSVC)
            add_compile_options(-mavx2 -mfma)
        endif()
    endif()
elseif(MSVC)
    add_compile_options(/W4 /std:c++20 /O2 /permissive-)
endif()
