"""SpaceTeknopoliVision - Vision-Language & Open-Vocabulary Unit Tests (Phase Y5).

Tests TokenizerContract, TextEncoder, ImageEncoder, EmbeddingStore,
OpenVocabularyClassifier, OpenVocabularyDetector, and PromptTemplates.
"""

from __future__ import annotations

import numpy as np
import pytest

from spaceteknopolivision.foundation.embedding_store import EmbeddingStore, compute_cache_key
from spaceteknopolivision.foundation.image_encoder import ImageEncoder
from spaceteknopolivision.foundation.open_vocabulary import (
    OpenVocabularyClassifier,
    OpenVocabularyDetector,
    PromptedDetection,
)
from spaceteknopolivision.foundation.prompt_templates import PromptTemplates
from spaceteknopolivision.foundation.text_encoder import TextEncoder
from spaceteknopolivision.foundation.tokenizer_contract import TokenizerContract


class TestTokenizerContract:
    """Verifies deterministic tokenizer contract, padding, masks, and hashes."""

    def test_basic_tokenization(self):
        tok = TokenizerContract(vocab_size=1024, max_seq_len=16)
        text = "a reconnaissance drone in clear sky"
        tokens = tok.tokenize(text)
        assert len(tokens) == 6
        assert "drone" in tokens

    def test_encoding_shapes_and_attention_mask(self):
        tok = TokenizerContract(vocab_size=1024, max_seq_len=10)
        encoded = tok.encode(["drone flying", "satellite over earth"])
        ids = encoded["input_ids"]
        masks = encoded["attention_mask"]

        assert ids.shape == (2, 10)
        assert masks.shape == (2, 10)
        # First token is CLS
        assert ids[0, 0] == tok.special_tokens[tok.CLS_TOKEN]
        # Active tokens have mask 1, trailing padding has mask 0
        assert masks[0, 0] == 1
        assert masks[0, -1] == 0

    def test_deterministic_revision_hash(self):
        tok1 = TokenizerContract(vocab_size=2048, max_seq_len=32, revision="rev_alpha")
        tok2 = TokenizerContract(vocab_size=2048, max_seq_len=32, revision="rev_alpha")
        tok_diff = TokenizerContract(vocab_size=2048, max_seq_len=32, revision="rev_beta")

        assert tok1.revision_hash == tok2.revision_hash
        assert tok1.revision_hash != tok_diff.revision_hash

    def test_non_ascii_and_empty_text_safety(self):
        tok = TokenizerContract()
        assert tok.tokenize("") == []
        assert tok.tokenize("   ") == []

        # UTF-8 Turkish and Cyrillic text
        tokens = tok.tokenize("İHA gökyüzünde uçuş yapıyor ve radar taraması")
        assert len(tokens) > 0
        encoded = tok.encode("İHA gökyüzünde")
        assert encoded["input_ids"].shape[1] == tok.max_seq_len


class TestEncoders:
    """Tests TextEncoder and ImageEncoder L2 normalization and determinism."""

    def test_text_encoder_normalization(self):
        tok = TokenizerContract(vocab_size=512, max_seq_len=8)
        enc = TextEncoder(vocab_size=512, embed_dim=64, seed=42)

        data = tok.encode(["reconnaissance aircraft", "thermal radar"])
        embeddings = enc.encode(data["input_ids"], data["attention_mask"], normalize=True)

        assert embeddings.shape == (2, 64)
        # L2 norm must be strictly 1.0 within numerical epsilon
        norms = np.linalg.norm(embeddings, axis=1)
        np.testing.assert_allclose(norms, np.ones(2), atol=1e-5)
        assert len(enc.weights_hash) == 16

    def test_image_encoder_normalization(self):
        img_enc = ImageEncoder(in_channels=3, embed_dim=64, seed=42)
        dummy_img = np.random.randint(0, 255, (2, 64, 64, 3)).astype(np.float32)

        embeds = img_enc.encode(dummy_img, normalize=True)
        assert embeds.shape == (2, 64)
        norms = np.linalg.norm(embeds, axis=1)
        np.testing.assert_allclose(norms, np.ones(2), atol=1e-5)
        assert len(img_enc.weights_hash) == 16


class TestEmbeddingStore:
    """Tests deterministic caching, chunking, and invalidation."""

    def test_cache_key_determinism(self):
        k1 = compute_cache_key("a thermal drone", "rev1", "hash_w", "prep1")
        k2 = compute_cache_key("a thermal drone", "rev1", "hash_w", "prep1")
        k_diff = compute_cache_key("a thermal drone", "rev2", "hash_w", "prep1")

        assert k1 == k2
        assert k1 != k_diff

    def test_store_insert_lookup_invalidation(self):
        store = EmbeddingStore(max_entries=5, chunk_size=2)
        vec = np.array([0.1, 0.2, 0.3], dtype=np.float32)

        key = "test_key_1"
        store.insert(key, vec)
        assert len(store) == 1

        recovered = store.lookup(key)
        assert recovered is not None
        np.testing.assert_allclose(recovered, vec, atol=1e-5)
        assert store.hits == 1

        # Miss
        assert store.lookup("unknown_key") is None
        assert store.misses == 1

        # Invalidate
        assert store.invalidate(key) is True
        assert store.lookup(key) is None

    def test_prompt_chunking(self):
        store = EmbeddingStore(chunk_size=3)
        prompts = ["p1", "p2", "p3", "p4", "p5", "p6", "p7"]
        chunks = store.chunk_prompts(prompts)
        assert len(chunks) == 3
        assert len(chunks[0]) == 3
        assert len(chunks[-1]) == 1


class TestOpenVocabularyPerception:
    """Tests zero-shot classification and open-vocabulary detection."""

    def test_zero_shot_classification(self):
        clf = OpenVocabularyClassifier()
        classes = ["drone", "car", "airplane"]

        dummy_img = np.random.rand(64, 64, 3).astype(np.float32)
        results = clf.predict(dummy_img, classes, unknown_threshold=0.2)

        assert len(results) == 1
        res = results[0]
        assert "category_id" in res
        assert "class_name" in res
        assert 0.0 <= res["calibrated_prob"] <= 1.0

    def test_unknown_class_rejection(self):
        clf = OpenVocabularyClassifier()
        classes = ["military_tank", "cargo_ship"]

        dummy_img = np.random.rand(64, 64, 3).astype(np.float32)
        # Set impossible high threshold -> must be rejected as unknown
        results = clf.predict(dummy_img, classes, unknown_threshold=0.999)
        assert len(results) == 1
        assert results[0]["is_known"] is False
        assert results[0]["class_name"] == "unknown"

    def test_open_vocabulary_detector(self):
        detector = OpenVocabularyDetector(default_threshold=0.1)
        dummy_img = np.zeros((128, 128, 3), dtype=np.uint8)

        proposals = np.array([
            [10.0, 10.0, 50.0, 50.0],
            [60.0, 60.0, 100.0, 100.0],
        ], dtype=np.float32)

        queries = ["drone", "satellite"]
        detections = detector.detect(dummy_img, queries, candidate_boxes=proposals, threshold=0.1)

        assert len(detections) > 0
        for det in detections:
            assert isinstance(det, PromptedDetection)
            assert det.box.shape == (4,)
            assert det.text_phrase in queries
            assert det.is_known is True
            d_dict = det.to_dict()
            assert "raw_similarity" in d_dict
            assert "calibrated_score" in d_dict

    def test_prompt_templates_ensemble(self):
        prompts = PromptTemplates.generate_prompts("aircraft")
        assert len(prompts) == len(PromptTemplates.DEFAULT_ENSEMBLE)
        assert "a photo of a aircraft" in prompts

        negatives = PromptTemplates.get_negative_prompts()
        assert "background" in negatives
