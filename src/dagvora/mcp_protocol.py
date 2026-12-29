import json
from typing import Any

SERVER_NAME = "dagvora"
SERVER_VERSION = "0.1.0"
# stateless: every request names its version in _meta, and there is no handshake
MODERN_PROTOCOL_VERSION = "2026-07-28"
# agreed on once, by initialize
LEGACY_PROTOCOL_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
# newest first
PROTOCOL_VERSIONS = (MODERN_PROTOCOL_VERSION, *LEGACY_PROTOCOL_VERSIONS)

PROTOCOL_VERSION_KEY = "io.modelcontextprotocol/protocolVersion"
SERVER_INFO_KEY = "io.modelcontextprotocol/serverInfo"

PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603
UNAUTHORIZED = -32001
HEADER_MISMATCH = -32020
UNSUPPORTED_PROTOCOL_VERSION = -32022


def error_response(
    request_id: str | int | None, code: int, message: str, data: Any = None
) -> dict[str, Any]:
    error: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        error["data"] = data
    return {"jsonrpc": "2.0", "id": request_id, "error": error}


def unsupported_version(version: str) -> tuple[int, str, dict[str, Any]]:
    return (
        UNSUPPORTED_PROTOCOL_VERSION,
        "Unsupported protocol version",
        {"supported": list(PROTOCOL_VERSIONS), "requested": version},
    )


def encode(message: Any) -> bytes:
    # json escapes newlines, so a message is always one line; replace, because
    # strict parsers refuse a lone surrogate such as one from a file name
    return json.dumps(message, ensure_ascii=False).encode("utf-8", "replace")
