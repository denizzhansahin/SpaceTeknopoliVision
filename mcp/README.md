# SpaceTeknopoliVision — Model Context Protocol (MCP) Bridge

**Optional Sibling Project:** STV + Ollama (Gemma 4) + EmbeddingGemma + Qdrant  
**Conforms to:** Master Plan (21 October 2026) Section 6.1–6.11, Section 8.2 & Section 10

---

## 1. Overview

The `mcp/` directory provides an optional, independent integration bridge connecting SpaceTeknopoliVision's real-time computer vision, robotic intelligence, and spatial state directly to Large Language Models (LLMs) and agent environments using Anthropic's **Model Context Protocol (MCP)** specification.

Key Design Tenet:
- **Core STV Independence:** STV core C++20 and Python SDK do not require Ollama, Qdrant, or MCP. They function 100% autonomously without this directory.
- **Authoritative Vision:** Ground-truth spatial tracks, entity memories, and 3D maps remain strictly owned by STV. LLM reasoning reads from STV evidence, but cannot overwrite ground-truth data.
- **Strict Read-Only Enforcement:** Actuation is forbidden in the default bridge; plans are generated as advisory proposals (`stv.propose_task`) requiring human/safety controller approval.
- **Text Embedding Boundaries:** Ollama's `EmbeddingGemma` is strictly used for text metadata and event facts; raw camera frames are never fed to text embedding models.

---

## 2. Directory Structure

```
mcp/
├── pyproject.toml             # Standalone dependencies
├── config.example.yaml        # Configuration template
├── server.py                  # Standalone MCP server (stdio / HTTP)
├── client_test.py             # Diagnostic test client
├── stv_adapter.py             # Read-only adapter to STV SDK / Server
├── ollama_adapter.py          # Ollama / EmbeddingGemma REST client
├── qdrant_store.py            # Qdrant vector database store
├── schemas.py                 # Pydantic / dataclass schemas
├── security.md                # Security and threat model
├── policies/
│   ├── tools_allowlist.yaml   # Allowed tools & limits
│   └── data_access.yaml       # Multi-tenant ACL
├── prompts/
│   ├── system.md              # Evidence-grounded system prompt
│   ├── task_planning.md       # Task proposal prompt
│   ├── vision_rag.md          # Spatial RAG prompt
│   └── user_template.md       # User query template
└── tests/                     # Security, ACL, injection & quality gate tests
```

---

## 3. Quickstart

### Running the MCP Server
```bash
# Via stdio (e.g. for Claude Desktop, Cursor, Antigravity IDE):
python -m mcp.server --config mcp/config.example.yaml --transport stdio

# Via local HTTP/SSE server (default 127.0.0.1:8780):
python -m mcp.server --config mcp/config.example.yaml --transport http --port 8780
```

### Testing Tools with the Diagnostic Client
```bash
python -m mcp.client_test --tool stv.get_health
python -m mcp.client_test --tool stv.list_streams
python -m mcp.client_test --tool stv.get_latest_result --args '{"stream_id": "camera-front"}'
```
