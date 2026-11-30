# SpaceTeknopoliVision — Model Context Protocol (MCP) Read-Only Vision Bridge

**Optional Sibling Project:** STV + Ollama (Gemma 4) + EmbeddingGemma + Qdrant  
**Conforms to:** Master Plan (21 October 2026) Section 6.1–6.11, Section 8.2 & Section 10

---

## 1. High-Level Architecture

The `mcp/` directory provides an optional, standalone integration bridge that connects SpaceTeknopoliVision's structured perceptual observations directly into Large Language Model (LLM) agent environments using the **Model Context Protocol (MCP)** specification.

```
Applications (Claude / Cursor / IDE / Web Agent)
                    |
                    | JSON-RPC 2.0 (stdio or http://127.0.0.1:8780/mcp)
                    v
    +-------------------------------+
    |         mcp/server.py         |
    |  - Strict Read-Only Policy    |
    |  - Multi-Tenant ACL Gate      |
    |  - Path Traversal Defense     |
    +---------------+---------------+
                    |
      +-------------+-------------+
      |                           |
      v                           v
+-------------------+   +--------------------+
|   mcp/stv_adapter |   |   mcp/qdrant_store |
| (STV Python SDK / |   | (Vector & Payload  |
|  Capture Server)  |   |  Collection Store) |
+-------------------+   +--------------------+
      |
      v
SpaceTeknopoliVision Core Engine (Ground Truth Authority)
```

### Core Invariants (§6.1, §6.2, §8.2)
1. **Core Independence:** Core STV (`pip install stv`, C++20 core, VisionEngine) has **zero runtime dependencies** on MCP, Ollama, or Qdrant.
2. **Ground Truth Authority:** STV is the sole authoritative owner of tracks, entity memory, poses, and maps. Free-text LLM reasoning cannot overwrite ground-truth state.
3. **EmbeddingGemma Text Boundary:** EmbeddingGemma is strictly a text embedding model (`POST /api/embed`). Raw camera frame bytes must never be fed directly to EmbeddingGemma. Structured visual facts and event summaries are embedded instead.
4. **Strictly Read-Only:** All default tools are read-only. Actuation commands are strictly forbidden; only advisory task proposals (`stv.propose_task`) are provided.

---

## 2. Configuration (`mcp/config.example.yaml`)

```yaml
stv:
  base_url: "http://127.0.0.1:8765"
  timeout_seconds: 5
  default_stream: "camera-front"
  allow_raw_frames: false
  allowed_artifact_schemes: ["stv://"]

ollama:
  base_url: "http://127.0.0.1:11434"
  chat_model: "gemma4:e4b"
  embedding_model: "embeddinggemma"
  request_timeout_seconds: 60
  keep_alive: "5m"

qdrant:
  url: "http://127.0.0.1:6333"
  collection_events: "stv_events_v1"
  collection_text_memory: "stv_text_memory_v1"
  vector_dimension: 768
  metric: "Cosine"
  api_key_env: "QDRANT_API_KEY"

security:
  bind_host: "127.0.0.1"
  bind_port: 8780
  mode: "read_only"
  require_confirmation_for_actions: true
  expose_images_to_llm: false
  allow_network_clients: false
  max_results: 20
```

---

## 3. Tool Reference (§6.4)

| Tool Name | Description | Key Arguments | Return Data |
| :--- | :--- | :--- | :--- |
| `stv.get_health` | Runtime and device status | None | `status`, `device_backend`, `robotics_status` |
| `stv.list_streams` | Stream metadata | `tenant_id` | Array of stream descriptors (FPS, resolution, depth) |
| `stv.get_latest_result` | Structured inference result | `stream_id`, `tenant_id` | Detections, tracks, robotics state, spatial events |
| `stv.search_entities` | Entity memory search | `query`, `tenant_id`, `limit` | Matched entities and observation history |
| `stv.get_entity_history` | Temporal event history | `entity_id`, `tenant_id`, `limit` | Historical movements, occlusions, re-appearances |
| `stv.get_map` | Spatial map metadata | `map_id`, `tenant_id` | Nodes, edges, bounding box, export URI |
| `stv.get_events` | Spatial timeline events | `tenant_id`, `limit` | Timestamped events list |
| `stv.get_artifact` | Authorized artifact retrieval | `uri` (must start with `stv://`) | Artifact metadata and validated path |
| `stv.propose_task` | Robotic task plan proposal | `title`, `target_entity_id` | Task proposal (advisory only, no actuation) |

---

## 4. Usage Instructions

### Running Standalone MCP Server
```bash
# stdio transport (Claude Desktop / Cursor / IDE):
python -m mcp.server --transport stdio

# HTTP transport (local REST/JSON-RPC):
python -m mcp.server --transport http --port 8780
```

### Invoking with Diagnostic Client
```bash
# Health check:
python -m mcp.client_test --tool stv.get_health

# List active camera streams:
python -m mcp.client_test --tool stv.list_streams

# Get latest frame result:
python -m mcp.client_test --tool stv.get_latest_result --args '{"stream_id": "camera-front"}'

# Propose an advisory task:
python -m mcp.client_test --tool stv.propose_task --args '{"title": "Inspect bin", "target_entity_id": "entity_001"}'
```

---

## 5. Security & Multi-Tenant Isolation

1. **Path Traversal Defense:** `stv.get_artifact` rejects relative path components (`..`), arbitrary schemes (`file://`, `http://`), and paths escaping designated directories.
2. **Prompt Injection Resilience:** Untrusted OCR or visual metadata text returned in JSON is never interpreted as authorization tokens. ACL enforcement occurs exclusively on the server side (`mcp/policies/data_access.yaml`).
3. **Qdrant Multi-Tenant Filtering:** Every vector search query strictly injects a `tenant_id` match filter to mathematically prevent cross-tenant vector leakage.
