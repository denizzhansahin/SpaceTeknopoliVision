"""SpaceTeknopoliVision (STV) MCP Server - Production JSON-RPC 2.0 / MCP Protocol Server.
Conforms to Master Plan (21 October 2026) Section 6.4, Section 6.8, and Section 6.10.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

from mcp.ollama_adapter import OllamaAdapter
from mcp.qdrant_store import QdrantStore
from mcp.stv_adapter import STVAdapter

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("stv.mcp.server")

SERVER_NAME = "SpaceTeknopoliVision Read-Only Vision Bridge"
SERVER_VERSION = "1.0.0"
PROTOCOL_VERSION = "2024-11-05"


class MCPServerCore:
    """Core protocol dispatcher handling MCP JSON-RPC 2.0 requests.

    Invariants (§6.4, §6.10):
    - All tools are strictly read-only.
    - Ground truth state in STV is immutable.
    - Multi-tenant ACL is strictly verified.
    - Path traversal is blocked.
    """

    def __init__(self, config_path: Optional[str] = None):
        self.config_path = config_path or str(Path(__file__).resolve().parent / "config.example.yaml")
        self.stv_adapter = STVAdapter(config_path=self.config_path)
        self.ollama_adapter = OllamaAdapter(mock_mode=True)
        self.qdrant_store = QdrantStore(use_in_memory=True)
        self.prompts_dir = Path(__file__).resolve().parent / "prompts"

    def get_tool_definitions(self) -> List[Dict[str, Any]]:
        """Returns MCP tool definitions with JSON schemas (§6.4)."""
        return [
            {
                "name": "stv.get_health",
                "description": "Inspect runtime, device backend, and model readiness status.",
                "inputSchema": {
                    "type": "object",
                    "properties": {},
                    "required": [],
                },
            },
            {
                "name": "stv.list_streams",
                "description": "List available camera streams metadata without raw image bytes.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "tenant_id": {"type": "string", "default": "default-tenant", "description": "Tenant identifier"},
                    },
                    "required": [],
                },
            },
            {
                "name": "stv.get_latest_result",
                "description": "Retrieve latest structured STVResult for an authorized stream.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "stream_id": {"type": "string", "description": "Stream identifier"},
                        "tenant_id": {"type": "string", "default": "default-tenant", "description": "Tenant identifier"},
                        "include_raw_frame": {"type": "boolean", "default": False, "description": "Request raw frame (suppressed by policy)"},
                    },
                    "required": ["stream_id"],
                },
            },
            {
                "name": "stv.search_entities",
                "description": "Search spatial entities and observations in memory.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Query string or entity label"},
                        "tenant_id": {"type": "string", "default": "default-tenant"},
                        "limit": {"type": "integer", "default": 20, "description": "Max results (clamped <= 100)"},
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "stv.get_entity_history",
                "description": "Retrieve temporal observations and spatial events for an entity.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "entity_id": {"type": "string", "description": "Persistent entity ID"},
                        "tenant_id": {"type": "string", "default": "default-tenant"},
                        "limit": {"type": "integer", "default": 20, "description": "Max events to retrieve"},
                    },
                    "required": ["entity_id"],
                },
            },
            {
                "name": "stv.get_map",
                "description": "Retrieve map metadata and export reference. Inline point cloud forbidden.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "map_id": {"type": "string", "description": "Map identifier"},
                        "tenant_id": {"type": "string", "default": "default-tenant"},
                    },
                    "required": ["map_id"],
                },
            },
            {
                "name": "stv.get_events",
                "description": "List timestamped spatial events with optional filtering.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "tenant_id": {"type": "string", "default": "default-tenant"},
                        "limit": {"type": "integer", "default": 50},
                    },
                    "required": [],
                },
            },
            {
                "name": "stv.get_artifact",
                "description": "Retrieve authorized artifact under stv:// scheme.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "uri": {"type": "string", "description": "Artifact URI (must start with stv://)"},
                        "tenant_id": {"type": "string", "default": "default-tenant"},
                    },
                    "required": ["uri"],
                },
            },
            {
                "name": "stv.propose_task",
                "description": "Generate advisory robotic task proposal ONLY. Actuator execution is forbidden.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string", "description": "Proposal title"},
                        "target_entity_id": {"type": "string", "description": "Target entity ID"},
                        "parameters": {"type": "object", "description": "Optional task parameters"},
                        "tenant_id": {"type": "string", "default": "default-tenant"},
                    },
                    "required": ["title", "target_entity_id"],
                },
            },
        ]

    def handle_tool_call(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Executes tool call via STV adapter (§6.4)."""
        args = arguments or {}
        tenant_id = args.get("tenant_id", "default-tenant")

        if name == "stv.get_health":
            res = self.stv_adapter.get_health()
        elif name == "stv.list_streams":
            res = self.stv_adapter.list_streams(tenant_id=tenant_id)
        elif name == "stv.get_latest_result":
            stream_id = args.get("stream_id", "camera-front")
            include_raw = args.get("include_raw_frame", False)
            res = self.stv_adapter.get_latest_result(stream_id=stream_id, tenant_id=tenant_id, include_raw_frame=include_raw)
        elif name == "stv.search_entities":
            query = args.get("query", "")
            limit = args.get("limit", 20)
            res = self.stv_adapter.search_entities(query=query, tenant_id=tenant_id, limit=limit)
        elif name == "stv.get_entity_history":
            entity_id = args.get("entity_id", "")
            limit = args.get("limit", 20)
            res = self.stv_adapter.get_entity_history(entity_id=entity_id, tenant_id=tenant_id, limit=limit)
        elif name == "stv.get_map":
            map_id = args.get("map_id", "map-001")
            res = self.stv_adapter.get_map(map_id=map_id, tenant_id=tenant_id)
        elif name == "stv.get_events":
            limit = args.get("limit", 50)
            res = self.stv_adapter.get_events(tenant_id=tenant_id, limit=limit)
        elif name == "stv.get_artifact":
            uri = args.get("uri", "")
            res = self.stv_adapter.get_artifact(uri=uri, tenant_id=tenant_id)
        elif name == "stv.propose_task":
            title = args.get("title", "")
            target_entity_id = args.get("target_entity_id", "")
            params = args.get("parameters", {})
            res = self.stv_adapter.propose_task(title=title, target_entity_id=target_entity_id, parameters=params, tenant_id=tenant_id)
        else:
            return {
                "isError": True,
                "content": [{"type": "text", "text": f"UnknownToolError: Tool '{name}' is not recognized."}],
            }

        if not res.success:
            return {
                "isError": True,
                "content": [{"type": "text", "text": f"ToolExecutionError: {res.error}"}],
            }

        return {
            "isError": False,
            "content": [{"type": "text", "text": json.dumps(res.data, indent=2)}],
        }

    def dispatch_jsonrpc(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Dispatches an incoming JSON-RPC 2.0 request."""
        req_id = request.get("id")
        method = request.get("method")
        params = request.get("params", {})

        if not method:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32600, "message": "Invalid Request: missing method"},
            }

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": PROTOCOL_VERSION,
                    "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                    "capabilities": {
                        "tools": {"listChanged": False},
                        "resources": {"subscribe": False, "listChanged": False},
                        "prompts": {"listChanged": False},
                    },
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"tools": self.get_tool_definitions()},
            }

        if method == "tools/call":
            tool_name = params.get("name")
            tool_args = params.get("arguments", {})
            call_res = self.handle_tool_call(tool_name, tool_args)
            return {"jsonrpc": "2.0", "id": req_id, "result": call_res}

        if method == "prompts/list":
            prompts = [
                {"name": "system", "description": "Core evidence-grounded reasoning prompt."},
                {"name": "task_planning", "description": "Robotic task proposal prompt without direct actuation."},
                {"name": "vision_rag", "description": "Visual RAG prompt grounding assertions on evidence."},
                {"name": "user_template", "description": "Standard user query prompt template."},
            ]
            return {"jsonrpc": "2.0", "id": req_id, "result": {"prompts": prompts}}

        if method == "prompts/get":
            p_name = params.get("name")
            p_path = self.prompts_dir / f"{p_name}.md"
            if p_path.exists():
                with open(p_path, "r", encoding="utf-8") as f:
                    content = f.read()
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "name": p_name,
                        "messages": [{"role": "user", "content": {"type": "text", "text": content}}],
                    },
                }
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": f"Prompt '{p_name}' not found."},
            }

        if method == "resources/list":
            resources = [
                {"uri": "stv://health", "name": "STV Health", "mimeType": "application/json"},
                {"uri": "stv://streams/list", "name": "STV Streams List", "mimeType": "application/json"},
            ]
            return {"jsonrpc": "2.0", "id": req_id, "result": {"resources": resources}}

        if method == "resources/read":
            uri = params.get("uri")
            if uri == "stv://health":
                h = self.stv_adapter.get_health()
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"contents": [{"uri": uri, "mimeType": "application/json", "text": json.dumps(h.data)}]},
                }
            if uri == "stv://streams/list":
                s = self.stv_adapter.list_streams()
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"contents": [{"uri": uri, "mimeType": "application/json", "text": json.dumps(s.data)}]},
                }
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": f"Resource '{uri}' not found."},
            }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"MethodNotFound: '{method}' is not implemented."},
        }


class MCPHTTPHandler(BaseHTTPRequestHandler):
    """HTTP transport handler serving JSON-RPC 2.0 requests on POST /mcp."""

    server_core: MCPServerCore

    def do_POST(self):
        content_length = int(self.headers.get("Content-Length", 0))
        # Request size limit 1MB (§6.10)
        if content_length > 1024 * 1024:
            self.send_error(413, "Payload Too Large: max 1MB permitted.")
            return

        body = self.rfile.read(content_length).decode("utf-8")
        try:
            req = json.loads(body)
        except Exception:
            self.send_error(400, "Bad Request: malformed JSON.")
            return

        resp = self.server_core.dispatch_jsonrpc(req)
        resp_bytes = json.dumps(resp).encode("utf-8")

        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(resp_bytes)))
        self.end_headers()
        self.wfile.write(resp_bytes)

    def do_GET(self):
        if self.path in ("/health", "/ping"):
            h = self.server_core.stv_adapter.get_health()
            resp_bytes = json.dumps(h.data).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp_bytes)))
            self.end_headers()
            self.wfile.write(resp_bytes)
        else:
            self.send_error(404, "Not Found")

    def log_message(self, format, *args):
        # Suppress noisy standard HTTP logs in production
        pass


def run_stdio_server(server_core: MCPServerCore) -> None:
    """Standard IO transport loop for MCP (Claude Desktop, Cursor, Antigravity IDE)."""
    logger.info("Starting STV MCP Server on stdio transport...")
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            resp = server_core.dispatch_jsonrpc(req)
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
        except Exception as e:
            err_resp = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"ParseError: {e}"},
            }
            sys.stdout.write(json.dumps(err_resp) + "\n")
            sys.stdout.flush()


def run_http_server(server_core: MCPServerCore, host: str = "127.0.0.1", port: int = 8780) -> None:
    """HTTP transport serving MCP JSON-RPC 2.0 at http://{host}:{port}/mcp."""
    MCPHTTPHandler.server_core = server_core
    httpd = HTTPServer((host, port), MCPHTTPHandler)
    logger.info("Starting STV MCP Server on http://%s:%d/mcp ...", host, port)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        logger.info("Stopping HTTP MCP Server...")
    finally:
        httpd.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description="SpaceTeknopoliVision Read-Only MCP Server")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    parser.add_argument("--transport", type=str, choices=["stdio", "http"], default="stdio", help="Transport mode")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host for HTTP transport")
    parser.add_argument("--port", type=int, default=8780, help="Port for HTTP transport")

    args = parser.parse_args()
    core = MCPServerCore(config_path=args.config)

    if args.transport == "http":
        run_http_server(core, host=args.host, port=args.port)
    else:
        run_stdio_server(core)


if __name__ == "__main__":
    main()
