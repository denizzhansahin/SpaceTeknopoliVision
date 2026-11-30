// tests/cpp/test_spatial_object_state_phase15.cpp
#include "test_framework.hpp"
#include <vector>
#include <cmath>
#include "stv/memory/object_state_detector.hpp"

using namespace stv::memory;

STV_TEST(SpatialObjectStatePhase15, CropChangeMetricsBlackVsActive) {
    size_t w = 64;
    size_t h = 64;
    size_t ch = 3;
    std::vector<uint8_t> black_crop(w * h * ch, 10); // Dim black screen
    std::vector<uint8_t> active_crop(w * h * ch, 10);

    // Draw an active incoming call UI pattern (green accept button in lower region)
    for (size_t y = 40; y < 55; ++y) {
        for (size_t x = 20; x < 44; ++x) {
            size_t idx = (y * w + x) * ch;
            active_crop[idx] = 30;      // R
            active_crop[idx + 1] = 220; // G (Green)
            active_crop[idx + 2] = 40;  // B
        }
    }
    // Caller name area
    for (size_t y = 15; y < 25; ++y) {
        for (size_t x = 15; x < 49; ++x) {
            size_t idx = (y * w + x) * ch;
            active_crop[idx] = 200;
            active_crop[idx + 1] = 200;
            active_crop[idx + 2] = 200;
        }
    }

    auto metrics = ObjectStateDetector::compute_crop_change(
        black_crop.data(),
        active_crop.data(),
        w, h, ch
    );

    ASSERT_TRUE(metrics.pixel_diff > 0.05f);
    ASSERT_TRUE(metrics.structure_diff > 0.005f);
    ASSERT_TRUE(metrics.composite_score > 0.02f);
    ASSERT_FALSE(metrics.is_glare_corrupted);

    // Test inference
    auto state_black = ObjectStateDetector::infer_crop_state(black_crop.data(), w, h, ch);
    ASSERT_EQ(state_black.argmax(), DisplayStateEnum::SCREEN_OFF);

    auto state_active = ObjectStateDetector::infer_crop_state(
        active_crop.data(), w, h, ch, /*has_call_ui_hints=*/true
    );
    ASSERT_EQ(state_active.argmax(), DisplayStateEnum::INCOMING_CALL_CANDIDATE);
}

STV_TEST(SpatialObjectStatePhase15, GlareSpikeRejection) {
    size_t w = 32;
    size_t h = 32;
    size_t ch = 3;
    // Saturated glare crop
    std::vector<uint8_t> glare_crop(w * h * ch, 250);

    std::vector<uint8_t> prev_crop(w * h * ch, 15);

    auto metrics = ObjectStateDetector::compute_crop_change(
        prev_crop.data(),
        glare_crop.data(),
        w, h, ch
    );

    ASSERT_TRUE(metrics.is_glare_corrupted);
    ASSERT_TRUE(metrics.glare_ratio > 0.50f);

    auto state_glare = ObjectStateDetector::infer_crop_state(glare_crop.data(), w, h, ch);
    ASSERT_EQ(state_glare.argmax(), DisplayStateEnum::UNREADABLE_GLARE_BLUR);
}

STV_TEST(SpatialObjectStatePhase15, HMMStateTransitionAndTemporalDamping) {
    StateLikelihoodVector prior;
    prior.probabilities.fill(0.05f);
    prior.probabilities[static_cast<size_t>(DisplayStateEnum::SCREEN_OFF)] = 0.85f;
    prior.normalize();

    ASSERT_EQ(prior.argmax(), DisplayStateEnum::SCREEN_OFF);

    // Single observation of incoming call
    StateLikelihoodVector obs;
    obs.probabilities.fill(0.05f);
    obs.probabilities[static_cast<size_t>(DisplayStateEnum::INCOMING_CALL_CANDIDATE)] = 0.85f;
    obs.normalize();

    auto posterior1 = ObjectStateDetector::update_hmm(prior, obs, 0.70f, 0.90f);
    // After 1 observation with strong stickiness, belief begins shifting
    ASSERT_TRUE(posterior1.probabilities[static_cast<size_t>(DisplayStateEnum::INCOMING_CALL_CANDIDATE)] > 0.40f);

    // Second consecutive observation confirms incoming call
    auto posterior2 = ObjectStateDetector::update_hmm(posterior1, obs, 0.70f, 0.90f);
    ASSERT_EQ(posterior2.argmax(), DisplayStateEnum::INCOMING_CALL_CANDIDATE);
    // But does not blow up to 1.0 (temporal damping prevents artificial certainty)
    ASSERT_TRUE(posterior2.max_prob() < 0.98f);
}
