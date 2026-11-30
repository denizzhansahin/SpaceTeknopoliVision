cmake_minimum_required(VERSION 3.20)
project(SpaceTeknopoliVision 
    VERSION 1.0.0 
    DESCRIPTION "Pure C++20 High-Performance Computer Vision & Hybrid Neuro-Transformer Engine"
    LANGUAGES C CXX
)

# Position Independent Code for static libraries used in shared modules
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Default to Release if not specified
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Module path
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(CompilerOptions)

# Include directories
include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/core_cpp/include
)

# Core C++20 Sources (All Subsystems: core, imaging, hal, runtime, cv, nn, tracker, stream, memory, learning, slam, spatial)
file(GLOB_RECURSE STV_CORE_SOURCES
    "core_cpp/src/core/*.cpp"
    "core_cpp/src/imaging/*.cpp"
    "core_cpp/src/hal/*.cpp"
    "core_cpp/src/runtime/*.cpp"
    "core_cpp/src/cv/*.cpp"
    "core_cpp/src/nn/*.cpp"
    "core_cpp/src/tracker/*.cpp"
    "core_cpp/src/stream/*.cpp"
    "core_cpp/src/memory/*.cpp"
    "core_cpp/src/learning/*.cpp"
    "core_cpp/src/slam/*.cpp"
    "core_cpp/src/spatial/*.cpp"
)

# stv_core static library
add_library(stv_core STATIC ${STV_CORE_SOURCES})

target_include_directories(stv_core PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/core_cpp/include>
    $<INSTALL_INTERFACE:include>
)

# Platform-specific system libraries
if(WIN32)
    target_link_libraries(stv_core PUBLIC psapi)
elseif(UNIX AND NOT APPLE)
    target_link_libraries(stv_core PUBLIC pthread dl)
endif()

# Check OpenMP support
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    target_link_libraries(stv_core PUBLIC OpenMP::OpenMP_CXX)
    message(STATUS "[STV-Build] OpenMP found and linked.")
endif()

# Test target
enable_testing()
file(GLOB_RECURSE STV_TEST_SOURCES
    "tests/cpp/*.cpp"
)

if(STV_TEST_SOURCES)
    add_executable(stv_unit_tests ${STV_TEST_SOURCES})
    target_include_directories(stv_unit_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/cpp)
    target_link_libraries(stv_unit_tests PRIVATE stv_core)
    add_test(NAME stv_unit_tests COMMAND stv_unit_tests)
endif()
