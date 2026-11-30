"""SpaceTeknopoliVision (STV) MCP Bridge - Ollama & EmbeddingGemma Adapter.
Conforms to Master Plan (21 October 2026) Section 6.2, Section 6.9, Section 6.10, and Section 11.
"""

from __future__ import annotations

import hashlib
import logging
import math
import time
from typing import Any, Dict, List, Optional, Union

import httpx

logger = logging.getLogger("stv.mcp.ollama")


class OllamaAdapter:
    """Interfaces with local Ollama server for Gemma 4 chat and EmbeddingGemma text embeddings.

    Core Invariant (§6.2):
    EmbeddingGemma is strictly a text embedding model.
    Feeding raw image pixels to EmbeddingGemma is prohibited.
    """

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        chat_model: str = "gemma4:e4b",
        embedding_model: str = "embeddinggemma",
        timeout_seconds: float = 60.0,
        mock_mode: bool = False,
    ):
        self.base_url = base_url.rstrip("/")
        self.chat_model = chat_model
        self.embedding_model = embedding_model
        self.timeout_seconds = timeout_seconds
        self.mock_mode = mock_mode
        self.vector_dim = 768

    def _generate_deterministic_mock_vector(self, text: str, dim: int = 768) -> List[float]:
        """Generates a reproducible, L2-normalized pseudo-embedding for testing and offline environments."""
        h = hashlib.sha256(text.encode("utf-8")).digest()
        # Seed pseudo-random sequence from hash
        raw_vals = []
        for i in range(dim):
            byte_val = h[i % len(h)]
            float_val = ((byte_val / 255.0) - 0.5) * (1.0 + ((i % 17) * 0.1))
            raw_vals.append(float_val)

        # L2-normalization for cosine distance
        norm = math.sqrt(sum(v * v for v in raw_vals)) or 1.0
        return [round(v / norm, 6) for v in raw_vals]

    def embed_text(
        self,
        input_data: Union[str, List[str]],
        model: Optional[str] = None,
    ) -> List[List[float]]:
        """Generates text embeddings via Ollama /api/embed (§6.2).

        Raises ValueError if raw binary image data is passed.
        """
        # Strict invariant enforcement (§6.2)
        if isinstance(input_data, (bytes, bytearray)):
            raise ValueError(
                "EmbeddingGemmaBoundaryError (§6.2): Cannot embed raw binary image bytes into a text embedding model. "
                "Use STV structured caption/object facts to produce text for EmbeddingGemma."
            )

        if isinstance(input_data, list):
            for item in input_data:
                if isinstance(item, (bytes, bytearray)):
                    raise ValueError(
                        "EmbeddingGemmaBoundaryError (§6.2): List contains raw binary image bytes. "
                        "Only string text facts may be embedded."
                    )
            texts = input_data
        else:
            texts = [input_data]

        selected_model = model or self.embedding_model

        if self.mock_mode:
            return [self._generate_deterministic_mock_vector(t, self.vector_dim) for t in texts]

        # Call live Ollama /api/embed
        url = f"{self.base_url}/api/embed"
        payload = {"model": selected_model, "input": texts}

        try:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                resp = client.post(url, json=payload)
                if resp.status_code == 200:
                    data = resp.json()
                    embeddings = data.get("embeddings", [])
                    if embeddings:
                        return embeddings
                logger.warning("Ollama /api/embed returned status %d. Falling back to mock embeddings.", resp.status_code)
        except Exception as e:
            logger.warning("Failed to connect to Ollama at %s: %s. Using deterministic fallback embeddings.", url, e)

        # Graceful degradation in offline environment
        return [self._generate_deterministic_mock_vector(t, self.vector_dim) for t in texts]

    def chat_complete(
        self,
        messages: List[Dict[str, str]],
        system_prompt: Optional[str] = None,
        model: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Interacts with Gemma 4 model via Ollama /api/chat (§6.9)."""
        selected_model = model or self.chat_model
        all_messages = []
        if system_prompt:
            all_messages.append({"role": "system", "content": system_prompt})
        all_messages.extend(messages)

        if self.mock_mode:
            # Deterministic mock reply citing evidence
            return {
                "model": selected_model,
                "message": {
                    "role": "assistant",
                    "content": (
                        "Based on SpaceTeknopoliVision evidence: Entity 'entity_001' (robot_arm) was observed "
                        "at confidence 0.942. Its latest spatial displacement was 18.5 px. "
                        "No physical action was executed; proposed plan requires human confirmation."
                    ),
                },
                "done": True,
            }

        url = f"{self.base_url}/api/chat"
        payload = {
            "model": selected_model,
            "messages": all_messages,
            "stream": False,
        }

        try:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                resp = client.post(url, json=payload)
                if resp.status_code == 200:
                    return resp.json()
                logger.warning("Ollama /api/chat returned status %d. Falling back to mock completion.", resp.status_code)
        except Exception as e:
            logger.warning("Failed to connect to Ollama chat at %s: %s. Using mock completion.", url, e)

        return {
            "model": selected_model,
            "message": {
                "role": "assistant",
                "content": "STV Evidence Bridge: Received observations. Ollama daemon offline; evidence preserved.",
            },
            "done": True,
        }
