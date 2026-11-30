"""SpaceTeknopoliVision (STV) MCP Bridge - Diagnostic Client Test Tool.
Conforms to Master Plan (21 October 2026) Section 6.5.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

from mcp.server import MCPServerCore


def run_diagnostic_client(tool_name: str, args_dict: Dict[str, Any], config_path: str = None) -> None:
    core = MCPServerCore(config_path=config_path)

    print("=" * 60)
    print(f" SpaceTeknopoliVision MCP Client Test")
    print(f" Tool: {tool_name}")
    print(f" Arguments: {json.dumps(args_dict)}")
    print("=" * 60)

    # 1. Initialize Handshake
    init_req = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "stv-test-client", "version": "1.0.0"},
        },
    }
    init_resp = core.dispatch_jsonrpc(init_req)
    print("\n[Handshake Result]")
    print(json.dumps(init_resp.get("result", {}), indent=2))

    # 2. Call Tool
    call_req = {
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {
            "name": tool_name,
            "arguments": args_dict,
        },
    }
    call_resp = core.dispatch_jsonrpc(call_req)
    print(f"\n[Tool Execution: {tool_name}]")
    if "result" in call_resp:
        result_content = call_resp["result"]
        is_error = result_content.get("isError", False)
        print(f"Status: {'ERROR' if is_error else 'SUCCESS'}")
        for item in result_content.get("content", []):
            print(item.get("text", ""))
    else:
        print("Error:")
        print(json.dumps(call_resp.get("error", {}), indent=2))

    print("=" * 60)


def main() -> None:
    parser = argparse.ArgumentParser(description="STV MCP Test Client")
    parser.add_argument("--tool", type=str, default="stv.get_health", help="Tool name to call")
    parser.add_argument("--args", type=str, default="{}", help="JSON string arguments")
    parser.add_argument("--config", type=str, default=None, help="Config path")

    parsed = parser.parse_args()
    try:
        args_data = json.loads(parsed.args)
    except Exception as e:
        print(f"Error parsing JSON args: {e}", file=sys.stderr)
        sys.exit(1)

    run_diagnostic_client(tool_name=parsed.tool, args_dict=args_data, config_path=parsed.config)


if __name__ == "__main__":
    main()
