#pragma once

#include <cstddef>
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <string>
#include <vector>

namespace stv::vision::ocr {

/**
 * @brief Output token sequence from CTC decoding.
 */
struct CTCDecodedSequence {
    int32_t tokens[256];
    int32_t length{0};
    float sequence_confidence{0.0f};
    char text[256];
};

/**
 * @brief Zero-heap Connectionist Temporal Classification (CTC) sequence decoder.
 */
class CTCDecoder {
public:
    /**
     * @brief Performs greedy best-path CTC decoding.
     * 
     * @param probs Probability matrix [timesteps * vocab_size].
     * @param timesteps Number of time frames T.
     * @param vocab_size Number of vocabulary tokens V.
     * @param blank_idx Index of blank symbol (default 0).
     * @param vocab Character lookup string of length vocab_size (optional).
     * @return CTCDecodedSequence decoded token IDs and text.
     */
    static CTCDecodedSequence decode_greedy(
        const float* probs,
        int32_t timesteps,
        int32_t vocab_size,
        int32_t blank_idx = 0,
        const char* vocab = nullptr
    ) noexcept {
        CTCDecodedSequence seq{};
        seq.text[0] = '\0';
        if (!probs || timesteps <= 0 || vocab_size <= 0) {
            return seq;
        }

        int32_t prev_token = -1;
        float log_prob_sum = 0.0f;
        int32_t emitted_tokens = 0;

        for (int32_t t = 0; t < timesteps; ++t) {
            const float* frame_probs = probs + (t * vocab_size);
            int32_t best_c = 0;
            float best_p = frame_probs[0];

            for (int32_t c = 1; c < vocab_size; ++c) {
                if (frame_probs[c] > best_p) {
                    best_p = frame_probs[c];
                    best_c = c;
                }
            }

            // Collapse identical consecutive non-blank tokens and filter blank
            if (best_c != blank_idx && best_c != prev_token) {
                if (seq.length < 255) {
                    seq.tokens[seq.length] = best_c;
                    if (vocab && best_c < static_cast<int32_t>(std::char_traits<char>::length(vocab))) {
                        seq.text[seq.length] = vocab[best_c];
                    } else {
                        seq.text[seq.length] = '?';
                    }
                    seq.length++;
                    seq.text[seq.length] = '\0';
                }
                log_prob_sum += std::log(std::max(best_p, 1e-9f));
                emitted_tokens++;
            }
            prev_token = best_c;
        }

        seq.sequence_confidence = emitted_tokens > 0 
            ? std::exp(log_prob_sum / static_cast<float>(emitted_tokens))
            : 0.0f;

        return seq;
    }
};

} // namespace stv::vision::ocr
