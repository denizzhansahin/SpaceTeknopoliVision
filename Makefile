# ============================================================================
# SpaceTeknopoliVision - Cross-Platform Makefile (macOS, Linux, Windows)
# ============================================================================
# Supports:
#   - macOS (Apple Silicon M1/M2/M3/M4 & Intel x86_64)
#   - Linux (x86_64 & ARM64)
#   - Windows (MinGW / MSYS2 / Git Bash / Clang / cmd.exe)
#   - Targets: make all | make build | make test | make clean | make cmake-build
# ============================================================================

INCLUDES = -Icore_cpp/include -Itests/cpp
BUILD_DIR = build
BASE_CXXFLAGS = -std=c++20 -O3 -Wall -Wextra -Wno-unused-parameter
LDFLAGS ?=

ifeq ($(OS),Windows_NT)
	TARGET_OS := Windows
	EXE_EXT := .exe
	ifeq ($(origin CXX),default)
		CXX := g++
	endif
	ARCH_FLAGS ?= -D_USE_MATH_DEFINES
	LDFLAGS += -lpsapi
	ifndef MSYSTEM
		SHELL := cmd.exe
	endif
	ifeq ($(findstring sh,$(notdir $(SHELL))),)
		# Native Windows cmd.exe
		MKDIR_P = if not exist "$(subst /,\,$(1))" mkdir "$(subst /,\,$(1))"
		RM_F = if exist "$(subst /,\,$(1))" del /Q "$(subst /,\,$(1))"
		RM_RF = if exist "$(subst /,\,$(1))" rmdir /S /Q "$(subst /,\,$(1))"
		RUN_BIN = $(subst /,\,$(1))
	else
		# MSYS2 / Git Bash on Windows
		MKDIR_P = mkdir -p $(1)
		RM_F = rm -f $(1)
		RM_RF = rm -rf $(1)
		RUN_BIN = ./$(1)
	endif
else
	UNAME_S := $(shell uname -s)
	UNAME_M := $(shell uname -m)
	EXE_EXT :=
	MKDIR_P = mkdir -p $(1)
	RM_F = rm -f $(1)
	RM_RF = rm -rf $(1)
	RUN_BIN = ./$(1)

	ifeq ($(UNAME_S),Darwin)
		TARGET_OS := macOS
		ifeq ($(origin CXX),default)
			CXX := clang++
		endif
		ifeq ($(UNAME_M),arm64)
			ARCH_FLAGS ?= -mcpu=apple-m1
		else
			ARCH_FLAGS ?= -mavx2 -mfma
		endif
	else
		TARGET_OS := Linux
		ifeq ($(origin CXX),default)
			CXX := g++
		endif
		LDFLAGS += -lpthread -ldl
		ifeq ($(UNAME_M),x86_64)
			ARCH_FLAGS ?= -mavx2 -mfma
		else ifeq ($(UNAME_M),aarch64)
			ARCH_FLAGS ?= -march=armv8.2-a+fp16+dotprod
		else
			ARCH_FLAGS ?=
		endif
	endif
endif

CXXFLAGS ?= $(BASE_CXXFLAGS) $(ARCH_FLAGS)

CORE_SRCS = \
	core_cpp/src/core/allocator.cpp \
	core_cpp/src/core/memory_gatekeeper.cpp \
	core_cpp/src/core/tensor.cpp \
	core_cpp/src/core/dlpack_bridge.cpp \
	core_cpp/src/core/tensor_pack.cpp \
	core_cpp/src/core/numerical_stability.cpp \
	core_cpp/src/imaging/color_convert.cpp \
	core_cpp/src/imaging/fused_isp.cpp \
	core_cpp/src/imaging/polygon_rasterizer.cpp \
	core_cpp/src/imaging/contour_extractor.cpp \
	core_cpp/src/hal/device_context.cpp \
	core_cpp/src/hal/cpu/cpu_simd_ops.cpp \
	core_cpp/src/hal/vulkan/vulkan_adreno_opt.cpp \
	core_cpp/src/hal/vulkan/vulkan_mali_opt.cpp \
	core_cpp/src/hal/vulkan/vulkan_backend.cpp \
	core_cpp/src/hal/gles/gles32_backend.cpp \
	core_cpp/src/runtime/stvm_serializer.cpp \
	core_cpp/src/runtime/stvm_crypto.cpp \
	core_cpp/src/runtime/graph_executor.cpp \
	core_cpp/src/stream/stream_capturer.cpp \
	core_cpp/src/stream/overlay_renderer.cpp \
	core_cpp/src/hal/cpu/negative_gate.cpp \
	core_cpp/src/imaging/dsp_isp_engine.cpp \
	core_cpp/src/nn/probabilistic_box_ops.cpp \
	core_cpp/src/hal/cuda/cudnn_accelerator.cpp \
	core_cpp/src/tracker/kalman_lapjv_tracker.cpp \
	core_cpp/src/memory/entity_store.cpp \
	core_cpp/src/memory/open_set_discovery.cpp \
	core_cpp/src/memory/object_3d_memory.cpp \
	core_cpp/src/memory/object_state_detector.cpp \
	core_cpp/src/memory/vector_index.cpp \
	core_cpp/src/learning/candidate_queue.cpp \
	core_cpp/src/slam/visual_odometry.cpp \
	core_cpp/src/slam/pose_graph.cpp \
	core_cpp/src/spatial/occupancy_grid.cpp \
	core_cpp/src/spatial/topological_graph.cpp \
	core_cpp/src/spatial/scene_graph.cpp \
	core_cpp/src/spatial/scene_exporter.cpp \
	core_cpp/src/spatial/physics_reasoner.cpp \
	core_cpp/src/spatial/navigation_interface.cpp \
	core_cpp/src/spatial/synthetic_scene_generator.cpp \
	core_cpp/src/spatial/heterogeneous_scheduler.cpp \
	core_cpp/src/spatial/reliability_security.cpp \
	core_cpp/src/spatial/operator_bridge.cpp \
	core_cpp/src/spatial/release_gate_evaluator.cpp \
	core_cpp/src/tracker/optical_flow_lk.cpp \
	core_cpp/src/imaging/moments_and_efd.cpp \
	core_cpp/src/nn/winograd_conv3x3.cpp \
	core_cpp/src/hal/heterogeneous_engine.cpp \
	core_cpp/src/nn/evidential_uncertainty.cpp \
	core_cpp/src/hal/mobile_soc_engine.cpp \
	core_cpp/src/imaging/level_set_pde.cpp \
	core_cpp/src/nn/hyperbolic_poincare.cpp \
	core_cpp/src/cv/geometric_transforms.cpp \
	core_cpp/src/cv/morphology.cpp \
	core_cpp/src/cv/filters_and_features.cpp \
	core_cpp/src/cv/color_and_connected_components.cpp \
	core_cpp/src/cv/integral_tensor.cpp \
	core_cpp/src/cv/guided_bilateral_filter.cpp \
	core_cpp/src/cv/adaptive_threshold.cpp \
	core_cpp/src/cv/morphology_vanherk.cpp \
	core_cpp/src/cv/clahe_radiometry.cpp \
	core_cpp/src/cv/perceptual_color_lab.cpp \
	core_cpp/src/cv/canny_scharr_edge.cpp \
	core_cpp/src/cv/connected_components_bbdt.cpp \
	core_cpp/src/cv/distance_transform_edt.cpp \
	core_cpp/src/cv/hough_radon_primitives.cpp \
	core_cpp/src/cv/structure_tensor_corners.cpp \
	core_cpp/src/cv/pyramidal_lk_optical_flow.cpp \
	core_cpp/src/cv/projective_homography_dlt.cpp \
	core_cpp/src/cv/lens_undistort_lut.cpp \
	core_cpp/src/cv/template_matcher_zncc.cpp \
	core_cpp/src/cv/poisson_seamless_blender.cpp \
	core_cpp/src/cv/fast_corner_detector.cpp \
	core_cpp/src/cv/brief_descriptor.cpp \
	core_cpp/src/cv/bf_matcher.cpp \
	core_cpp/src/cv/orb_feature_engine.cpp \
	core_cpp/src/cv/sift_feature_engine.cpp \
	core_cpp/src/cv/surf_feature_engine.cpp \
	core_cpp/src/cv/approx_nn_index.cpp \
	core_cpp/src/cv/distance_peak_extractor.cpp \
	core_cpp/src/cv/watershed_segmenter.cpp \
	core_cpp/src/cv/slic_superpixel_engine.cpp \
	core_cpp/src/cv/grabcut_segmenter.cpp \
	core_cpp/src/cv/mog2_background_subtractor.cpp \
	core_cpp/src/cv/knn_background_subtractor.cpp \
	core_cpp/src/cv/fft_engine.cpp \
	core_cpp/src/cv/dct_engine.cpp \
	core_cpp/src/cv/phase_correlator.cpp \
	core_cpp/src/cv/integral_histogram.cpp \
	core_cpp/src/cv/farneback_optical_flow.cpp \
	core_cpp/src/cv/camshift_tracker.cpp \
	core_cpp/src/cv/geometry_primitives.cpp \
	core_cpp/src/cv/inpaint_fmm.cpp \
	core_cpp/src/cv/inpaint_navier_stokes.cpp \
	core_cpp/src/cv/active_contour_engine.cpp

TEST_SRCS = \
	tests/cpp/test_main.cpp \
	tests/cpp/test_allocator_tensor.cpp \
	tests/cpp/test_fused_isp.cpp \
	tests/cpp/test_geom_engine.cpp \
	tests/cpp/test_ms_deform.cpp \
	tests/cpp/test_training_kernels.cpp \
	tests/cpp/test_hal.cpp \
	tests/cpp/test_mobile_vulkan.cpp \
	tests/cpp/test_stream_engine.cpp \
	tests/cpp/test_negative_gate.cpp \
	tests/cpp/test_dsp_isp.cpp \
	tests/cpp/test_probabilistic_geometry.cpp \
	tests/cpp/test_cudnn_accelerator.cpp \
	tests/cpp/test_temporal_tracker.cpp \
	tests/cpp/test_moments_and_efd.cpp \
	tests/cpp/test_winograd_conv3x3.cpp \
	tests/cpp/test_heterogeneous_and_evidential.cpp \
	tests/cpp/test_mobile_levelset_poincare.cpp \
	tests/cpp/test_stv_cv_and_advanced_architectures.cpp \
	tests/cpp/test_stv_cv_types_and_contracts.cpp \
	tests/cpp/test_stv_cv_faz_17_3_a.cpp \
	tests/cpp/test_stv_cv_faz_17_3_b.cpp \
	tests/cpp/test_stv_cv_faz_17_3_c.cpp \
	tests/cpp/test_stv_cv_faz_17_3_d.cpp \
	tests/cpp/test_stv_cv_faz_17_3_e.cpp \
	tests/cpp/test_stv_cv_faz_17_3_f.cpp \
	tests/cpp/test_stv_cv_faz_17_3_g.cpp \
	tests/cpp/test_stv_cv_faz_17_3_h.cpp \
	tests/cpp/test_stv_cv_faz_17_3_i.cpp \
	tests/cpp/test_vision_contracts.cpp \
	tests/cpp/test_vision_graph.cpp \
	tests/cpp/test_stvm_fuzz.cpp \
	tests/cpp/test_feature_fusion.cpp \
	tests/cpp/test_scheduler.cpp \
	tests/cpp/test_soak_stream.cpp \
	tests/cpp/test_task_contracts.cpp \
	tests/cpp/test_data_lineage.cpp \
	tests/cpp/test_task_zoo.cpp \
	tests/cpp/test_gradient_policy.cpp \
	tests/cpp/test_vision_language.cpp \
	tests/cpp/test_distillation.cpp \
	tests/cpp/test_precision_and_scaling.cpp \
	tests/cpp/test_compiler_and_quantization.cpp \
	tests/cpp/test_geometry3d.cpp \
	tests/cpp/test_video_anomaly_ocr.cpp \
	tests/cpp/test_observability_and_security.cpp \
	tests/cpp/test_release_manifest.cpp \
	tests/cpp/test_core_hardening.cpp \
	tests/cpp/test_spatial_contracts.cpp \
	tests/cpp/test_spatial_session_cpp.cpp \
	tests/cpp/test_spatial_geometry_phase3.cpp \
	tests/cpp/test_spatial_perception_phase4.cpp \
	tests/cpp/test_spatial_tracking_phase5.cpp \
	tests/cpp/test_spatial_entity_phase6.cpp \
	tests/cpp/test_spatial_vo_phase7.cpp \
	tests/cpp/test_spatial_pose_graph_phase8.cpp \
	tests/cpp/test_spatial_occupancy_phase9.cpp \
	tests/cpp/test_spatial_topological_phase10.cpp \
	tests/cpp/test_spatial_scene_graph_phase11.cpp \
	tests/cpp/test_spatial_open_set_phase12.cpp \
	tests/cpp/test_spatial_object_3d_phase13.cpp \
	tests/cpp/test_spatial_viewer_phase14.cpp \
	tests/cpp/test_spatial_object_state_phase15.cpp \
	tests/cpp/test_spatial_vector_memory_phase16.cpp \
	tests/cpp/test_spatial_learning_phase17.cpp \
	tests/cpp/test_spatial_physics_phase18.cpp \
	tests/cpp/test_spatial_navigation_phase19.cpp \
	tests/cpp/test_spatial_simulation_phase20.cpp \
	tests/cpp/test_spatial_performance_phase21.cpp \
	tests/cpp/test_spatial_reliability_phase22.cpp \
	tests/cpp/test_spatial_operator_phase23.cpp \
	tests/cpp/test_spatial_release_phase24.cpp \
	tests/cpp/test_unified_result_sdk.cpp \
	tests/cpp/test_temporal_memory_contracts_phase1.cpp \
	tests/cpp/test_temporal_memory_core_phase2.cpp \
	tests/cpp/test_temporal_memory_mvp_phase3.cpp




AR ?= ar
CORE_OBJS = $(patsubst core_cpp/src/%.cpp, $(BUILD_DIR)/obj/core/%.o, $(CORE_SRCS))
TEST_OBJS = $(patsubst tests/cpp/%.cpp, $(BUILD_DIR)/obj/tests/%.o, $(TEST_SRCS))

LIB_STV = $(BUILD_DIR)/libstv_core.a
TEST_BIN = $(BUILD_DIR)/stv_unit_tests$(EXE_EXT)
SANITIZER_BIN = $(BUILD_DIR)/stv_unit_tests_asan$(EXE_EXT)

.PHONY: all build clean test test-sanitizers cmake-build cmake-test info

all: $(LIB_STV) $(TEST_BIN)

build: all

info:
	@echo "[STV Build Info]"
	@echo "  OS        : $(TARGET_OS)"
	@echo "  Shell     : $(SHELL)"
	@echo "  CXX       : $(CXX)"
	@echo "  CXXFLAGS  : $(CXXFLAGS)"
	@echo "  LDFLAGS   : $(LDFLAGS)"
	@echo "  Output    : $(LIB_STV) | $(TEST_BIN)"

$(BUILD_DIR)/obj/core/%.o: core_cpp/src/%.cpp
	@$(call MKDIR_P,$(dir $@))
	$(CXX) $(CXXFLAGS) $(INCLUDES) -c $< -o $@

$(BUILD_DIR)/obj/tests/%.o: tests/cpp/%.cpp
	@$(call MKDIR_P,$(dir $@))
	$(CXX) $(CXXFLAGS) $(INCLUDES) -c $< -o $@

$(LIB_STV): $(CORE_OBJS)
	@$(call MKDIR_P,$(BUILD_DIR))
	@$(call RM_F,$@)
	$(AR) rcs $@ $^

$(TEST_BIN): $(TEST_OBJS) $(LIB_STV)
	@$(call MKDIR_P,$(BUILD_DIR))
	$(CXX) $(CXXFLAGS) $(INCLUDES) $^ $(LDFLAGS) -o $@

test: $(TEST_BIN)
	$(call RUN_BIN,$(TEST_BIN))

test-sanitizers:
	@$(call MKDIR_P,$(BUILD_DIR)/sanitizer)
	$(CXX) -std=c++20 -O1 -g -fsanitize=address,undefined $(INCLUDES) $(CORE_SRCS) $(TEST_SRCS) $(LDFLAGS) -o $(SANITIZER_BIN)
	$(call RUN_BIN,$(SANITIZER_BIN))

cmake-build:
	cmake -B $(BUILD_DIR)/cmake -DCMAKE_BUILD_TYPE=Release
	cmake --build $(BUILD_DIR)/cmake --config Release --parallel

cmake-test: cmake-build
	ctest --test-dir $(BUILD_DIR)/cmake -C Release --output-on-failure

clean:
	$(call RM_RF,$(BUILD_DIR))
