import asyncio
import base64
import binascii
import hmac
import ipaddress
import json
import logging
import re
import uuid
from collections.abc import Iterable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from http import HTTPStatus
from typing import Any, Protocol
from urllib.parse import urlsplit
from weakref import WeakValueDictionary

from .mcp_protocol import (
    HEADER_MISMATCH,
    INVALID_PARAMS,
    INVALID_REQUEST,
    LEGACY_PROTOCOL_VERSIONS,
    METHOD_NOT_FOUND,
    PARSE_ERROR,
    PROTOCOL_VERSION_KEY,
    PROTOCOL_VERSIONS,
    SERVER_NAME,
    SERVER_VERSION,
    UNAUTHORIZED,
    UNSUPPORTED_PROTOCOL_VERSION,
    encode,
    error_response,
    unsupported_version,
)

_logger = logging.getLogger(__name__)

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8766
DEFAULT_PATH = "/mcp"
HEALTH_PATH = "/health"

_MAX_HEADER_BYTES = 64 * 1024
_MAX_BODY_BYTES = 4 * 1024 * 1024
# for the whole request to arrive, not for its answer
_REQUEST_TIMEOUT_S = 30.0
_KEEP_ALIVE_S = 15.0
# to let a refused client finish sending, so that it gets to read the refusal
_LINGER_S = 1.0

# these can take from minutes to hours; every other request is answered at once
_LONG_TOOLS = frozenset({"dagvora_plan", "dagvora_run", "dagvora_resume"})
# later versions send one message per request
_BATCH_VERSIONS = (None, "2025-03-26", "2024-11-05")

_LOCAL_ORIGIN = re.compile(r"http://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?")
_AUTHORITY = re.compile(r"(\[[^\]]*\]|[^:]*)(?::\d*)?")
_HOST_NAME = re.compile(r"\[[0-9a-f:.]+\]|[a-z0-9_.-]+")
_BEARER = re.compile(r"bearer[ \t]+(.+)", re.IGNORECASE)
# what a header can carry unchanged
_AUTH_TOKEN = re.compile(r"[!-~]+")
_TOKEN = re.compile(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+")
_PATH = re.compile(r"/[A-Za-z0-9._~/-]*")

_ERROR_STATUS = {
    PARSE_ERROR: HTTPStatus.BAD_REQUEST,
    INVALID_REQUEST: HTTPStatus.BAD_REQUEST,
    HEADER_MISMATCH: HTTPStatus.BAD_REQUEST,
    UNSUPPORTED_PROTOCOL_VERSION: HTTPStatus.BAD_REQUEST,
    METHOD_NOT_FOUND: HTTPStatus.NOT_FOUND,
}


class Calls:
    # the tool calls that one client is waiting for, by request id, so that it can
    # cancel its own and nobody else's
    def __init__(self) -> None:
        self.running: dict[str | int, asyncio.Task[Any]] = {}
        self.cancelled: set[str | int] = set()


class MessageHandler(Protocol):
    async def handle_message(self, message: Any, calls: Calls | None = None) -> Any:
        ...


class _Refusal(Exception):
    # a request that is not even a readable mcp message
    def __init__(
        self,
        status: HTTPStatus,
        message: str,
        *,
        code: int = INVALID_REQUEST,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.headers = headers or {}


@dataclass(frozen=True)
class _Request:
    method: str
    path: str
    version: str
    # by lower-case name; repeated ones are joined with a comma
    headers: dict[str, str]


def is_loopback(host: str) -> bool:
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


def normalize_path(path: str) -> str:
    path = "/" + path.lstrip("/")
    if not _PATH.fullmatch(path):
        raise ValueError(f"not a plain url path: {path}")
    if path == HEALTH_PATH:
        raise ValueError(f"{HEALTH_PATH} is the health check")
    return path


def normalize_host(host: str) -> str:
    # as it is compared: a proxy may or may not name its port
    authority = _AUTHORITY.fullmatch(host.strip().lower())
    if authority is None or not _HOST_NAME.fullmatch(authority[1]):
        raise ValueError(f"not a host name: {host}")
    return authority[1]


def check_auth_token(token: str) -> str:
    # one that no request could present must not look like protection. the message
    # leaves out the token, because it ends up in logs
    if not token:
        raise ValueError("the bearer token is empty")
    if not _AUTH_TOKEN.fullmatch(token):
        raise ValueError(
            "the bearer token must be one line of ASCII characters without spaces"
        )
    return token


def endpoint_url(host: str, port: int, path: str) -> str:
    # an address to connect to, which a wildcard is not
    host = {"": "127.0.0.1", "0.0.0.0": "127.0.0.1", "::": "::1"}.get(host, host)
    return f"http://{f'[{host}]' if ':' in host else host}:{port}{path}"


class StreamableHTTPServer:
    # one connection serves one request. that costs nothing noticeable on one machine,
    # and it means that whatever happens to the connection during a call is about it
    def __init__(
        self,
        handler: MessageHandler,
        host: str = DEFAULT_HOST,
        port: int = DEFAULT_PORT,
        path: str = DEFAULT_PATH,
        *,
        allowed_origins: Iterable[str] = (),
        allowed_hosts: Iterable[str] = (),
        auth_token: str | None = None,
        keep_alive_s: float = _KEEP_ALIVE_S,
        max_body_bytes: int = _MAX_BODY_BYTES,
        request_timeout_s: float = _REQUEST_TIMEOUT_S,
    ) -> None:
        self._handler = handler
        self._host = host
        self._port = port
        self._path = normalize_path(path)
        self._allowed_origins = {
            origin.rstrip("/").lower() for origin in allowed_origins
        }
        self._allowed_hosts = {normalize_host(name) for name in allowed_hosts}
        self._auth_token = (
            None if auth_token is None else check_auth_token(auth_token).encode()
        )
        self._keep_alive_s = keep_alive_s
        self._max_body_bytes = max_body_bytes
        self._request_timeout_s = request_timeout_s
        self._server: asyncio.Server | None = None
        self._closing = False
        self._connections: set[asyncio.Task[None]] = set()
        # a legacy client cancels in a request of its own, and only a session id tells
        # whose it is. nothing else depends on one: any id, or none, is served, and an
        # entry lasts only as long as a call does
        self._sessions: WeakValueDictionary[str, Calls] = WeakValueDictionary()

    @property
    def bound_port(self) -> int:
        # differs from the port asked for when that was 0
        if self._server is None or not self._server.sockets:
            raise RuntimeError("the server is not running")
        port: int = self._server.sockets[0].getsockname()[1]
        return port

    @property
    def url(self) -> str:
        return endpoint_url(self._host, self.bound_port, self._path)

    async def start(self) -> None:
        self._server = await asyncio.start_server(
            self._serve_connection, self._host, self._port, limit=_MAX_HEADER_BYTES
        )

    async def close(self) -> None:
        # cancels the calls in progress, whose runs can then be resumed
        self._closing = True
        if self._server is not None:
            self._server.close()
        for connection in self._connections:
            connection.cancel()
        if self._connections:
            await asyncio.wait(self._connections)

    async def __aenter__(self) -> "StreamableHTTPServer":
        await self.start()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    # connections

    async def _serve_connection(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        connection = asyncio.current_task()
        assert connection is not None
        self._connections.add(connection)
        try:
            # one that was accepted just before the server closed
            if not self._closing:
                await self._serve_request(reader, writer)
                writer.write_eof()
                # closing with input unread would reset the connection and could take
                # the response with it
                async with asyncio.timeout(_LINGER_S):
                    await _until_gone(reader)
        except asyncio.CancelledError:
            # only close() does this, and it needs no more than the end of the task
            pass
        except OSError:
            # the client is gone, or timed out: it has its response but does not hang up
            pass
        except Exception:
            _logger.exception("cannot serve a request")
        finally:
            self._connections.discard(connection)
            writer.close()

    async def _serve_request(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        head_only = False
        try:
            try:
                async with asyncio.timeout(self._request_timeout_s):
                    request = await _read_head(reader)
                    if request is None:
                        return
                    head_only = request.method == "HEAD"
                    self._check_sender(request)
                    if self._is_health_check(request):
                        body = encode(self._health())
                        await _respond(writer, HTTPStatus.OK, body, head_only=head_only)
                        return
                    self._check_target(request)
                    body = await _read_body(
                        reader, writer, request, self._max_body_bytes
                    )
            except TimeoutError:
                raise _Refusal(
                    HTTPStatus.REQUEST_TIMEOUT, "the request did not arrive in time"
                ) from None
            except asyncio.IncompleteReadError:
                raise _Refusal(
                    HTTPStatus.BAD_REQUEST, "the request is incomplete"
                ) from None
            try:
                message = json.loads(body)
            except (ValueError, RecursionError) as error:
                raise _Refusal(
                    HTTPStatus.BAD_REQUEST, f"parse error: {error}", code=PARSE_ERROR
                ) from None
        except _Refusal as refusal:
            response = error_response(None, refusal.code, str(refusal))
            if refusal.code != PARSE_ERROR:
                # it answers no message in particular
                del response["id"]
            await _respond(
                writer,
                refusal.status,
                encode(response),
                refusal.headers,
                head_only=head_only,
            )
            return
        await self._answer(request, message, reader, writer)

    def _check_sender(self, request: _Request) -> None:
        # a web page can make a browser send requests here, also under a name of its own
        # that it points at this machine
        host = request.headers.get("host")
        if host is None and request.version == "HTTP/1.1":
            raise _Refusal(HTTPStatus.BAD_REQUEST, "the Host header is missing")
        if host is not None and not self._is_allowed_host(host):
            raise _Refusal(HTTPStatus.FORBIDDEN, f"host not allowed: {host}")
        origin = request.headers.get("origin")
        if (
            origin is not None
            and not _LOCAL_ORIGIN.fullmatch(origin.lower())
            and origin.lower() not in self._allowed_origins
        ):
            raise _Refusal(HTTPStatus.FORBIDDEN, f"origin not allowed: {origin}")

    def _is_allowed_host(self, host: str) -> bool:
        if not self._allowed_hosts and not is_loopback(self._host):
            # which names lead to this computer is not known
            return True
        authority = _AUTHORITY.fullmatch(host.lower())
        return authority is not None and (
            is_loopback(authority[1]) or authority[1] in self._allowed_hosts
        )

    def _check_token(self, request: _Request) -> None:
        if self._auth_token is None:
            return
        given = _BEARER.fullmatch(request.headers.get("authorization", ""))
        if given is None or not hmac.compare_digest(
            given[1].encode("latin-1"), self._auth_token
        ):
            raise _Refusal(
                HTTPStatus.UNAUTHORIZED,
                "Unauthorized",
                code=UNAUTHORIZED,
                headers={"WWW-Authenticate": f'Bearer realm="{SERVER_NAME}"'},
            )

    def _is_health_check(self, request: _Request) -> bool:
        if request.path != HEALTH_PATH:
            return False
        if request.method not in ("GET", "HEAD"):
            raise _method_not_allowed(request, "GET, HEAD")
        return True

    def _health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "server": SERVER_NAME,
            "version": SERVER_VERSION,
            "endpoint": self._path,
        }

    def _check_target(self, request: _Request) -> None:
        if request.path != self._path:
            raise _Refusal(
                HTTPStatus.NOT_FOUND,
                f"nothing at {request.path}; the MCP endpoint is {self._path}",
            )
        # before anything else about the endpoint, and before the body is read
        self._check_token(request)
        if request.method != "POST":
            # GET streams and DELETE belonged to the sessions of earlier versions
            raise _method_not_allowed(request, "POST")
        media_type = request.headers.get("content-type", "").partition(";")[0]
        if media_type.strip().lower() != "application/json":
            raise _Refusal(
                HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                "Content-Type must be application/json",
            )
        accepted = _accepted(request)
        if not accepted & {
            "application/json",
            "application/*",
            "text/event-stream",
            "text/*",
            "*/*",
        }:
            raise _Refusal(
                HTTPStatus.NOT_ACCEPTABLE,
                "Accept must allow application/json or text/event-stream",
            )

    # messages

    async def _answer(
        self,
        request: _Request,
        message: Any,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        version = request.headers.get("mcp-protocol-version")
        if (refused := _check_metadata(request, message, version)) is not None:
            await _respond(writer, HTTPStatus.BAD_REQUEST, encode(refused))
            return
        headers = {}
        session_id = request.headers.get("mcp-session-id")
        if isinstance(message, dict) and message.get("method") == "initialize":
            session_id = uuid.uuid4().hex
            headers["Mcp-Session-Id"] = session_id
        calls = self._calls_of(session_id)
        call = asyncio.create_task(
            self._handler.handle_message(_with_version(message, version), calls)
        )
        streaming = _is_long(message) and "text/event-stream" in _accepted(request)
        if not await self._wait(call, reader, writer, streaming=streaming):
            return
        response = call.result()
        if streaming:
            # no response when the client has cancelled the call
            if response is not None:
                writer.write(b"data: " + encode(response) + b"\n\n")
                await writer.drain()
        elif response is None:
            await _respond(writer, HTTPStatus.ACCEPTED)
        else:
            status = _status(response, version)
            await _respond(writer, status, encode(response), headers)

    def _calls_of(self, session_id: str | None) -> Calls:
        calls = self._sessions.get(session_id) if session_id else None
        if calls is None:
            calls = Calls()
            if session_id:
                self._sessions[session_id] = calls
        return calls

    async def _wait(
        self,
        call: asyncio.Task[Any],
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        *,
        streaming: bool,
    ) -> bool:
        # whether there is still someone to answer. nobody can come back for the answer
        # later, so a client that hangs up has cancelled its call
        gone = asyncio.create_task(_until_gone(reader))
        try:
            if streaming:
                _write_head(
                    writer,
                    HTTPStatus.OK,
                    {
                        "Content-Type": "text/event-stream",
                        "Cache-Control": "no-cache",
                        "X-Accel-Buffering": "no",
                    },
                )
            while True:
                done, _ = await asyncio.wait(
                    {call, gone},
                    timeout=self._keep_alive_s if streaming else None,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if call in done:
                    return True
                if gone in done:
                    _logger.warning("a client hung up, so its call was cancelled")
                    return False
                # not drained: a client that reads nothing must not hold up the call
                writer.write(b":\r\n")
        finally:
            gone.cancel()
            call.cancel()
            # the workers of a cancelled call are stopped before this goes on
            await asyncio.wait({call, gone})


# requests


async def _read_head(reader: asyncio.StreamReader) -> _Request | None:
    try:
        head = await reader.readuntil(b"\r\n\r\n")
    except asyncio.LimitOverrunError:
        raise _Refusal(
            HTTPStatus.REQUEST_HEADER_FIELDS_TOO_LARGE, "the headers are too large"
        ) from None
    except asyncio.IncompleteReadError as error:
        if error.partial:
            raise
        # connected and left, as a port check does
        return None
    request_line, *lines = head.decode("latin-1")[:-4].split("\r\n")
    parts = request_line.split(" ")
    if len(parts) != 3 or parts[2] not in ("HTTP/1.1", "HTTP/1.0"):
        raise _Refusal(HTTPStatus.BAD_REQUEST, "not an HTTP/1.1 request")
    method, target, version = parts
    headers: dict[str, str] = {}
    for line in lines:
        name, separator, value = line.partition(":")
        if not separator or not _TOKEN.fullmatch(name):
            raise _Refusal(HTTPStatus.BAD_REQUEST, "malformed header")
        name, value = name.lower(), value.strip(" \t")
        # joined, a header that may not repeat is no longer valid
        headers[name] = f"{headers[name]}, {value}" if name in headers else value
    try:
        path = urlsplit(target).path
    except ValueError:
        raise _Refusal(HTTPStatus.BAD_REQUEST, "malformed request target") from None
    return _Request(method, path, version, headers)


async def _read_body(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    request: _Request,
    limit: int,
) -> bytes:
    encoding = request.headers.get("transfer-encoding")
    length = request.headers.get("content-length")
    if encoding is not None and length is not None:
        # which one counts is how requests get smuggled past a proxy
        raise _Refusal(
            HTTPStatus.BAD_REQUEST, "both Transfer-Encoding and Content-Length"
        )
    if encoding is not None and encoding.lower() != "chunked":
        raise _Refusal(
            HTTPStatus.NOT_IMPLEMENTED, f"unsupported Transfer-Encoding: {encoding}"
        )
    if length is not None and not re.fullmatch(r"[0-9]{1,18}", length):
        raise _Refusal(HTTPStatus.BAD_REQUEST, "malformed Content-Length")
    size = int(length or 0)
    if size > limit:
        raise _too_large(limit)
    if request.headers.get("expect", "").lower() == "100-continue":
        writer.write(b"HTTP/1.1 100 Continue\r\n\r\n")
    if encoding is None:
        return await reader.readexactly(size)
    return await _read_chunks(reader, limit)


async def _read_chunks(reader: asyncio.StreamReader, limit: int) -> bytes:
    body = bytearray()
    try:
        while True:
            line = await reader.readuntil(b"\r\n")
            digits = line.partition(b";")[0].strip()
            if not re.fullmatch(rb"[0-9A-Fa-f]{1,16}", digits):
                raise _Refusal(HTTPStatus.BAD_REQUEST, "malformed chunk")
            size = int(digits, 16)
            if size == 0:
                break
            if len(body) + size > limit:
                raise _too_large(limit)
            body += await reader.readexactly(size)
            if await reader.readexactly(2) != b"\r\n":
                raise _Refusal(HTTPStatus.BAD_REQUEST, "malformed chunk")
        # trailers, which nothing here uses
        while await reader.readuntil(b"\r\n") != b"\r\n":
            pass
    except asyncio.LimitOverrunError:
        raise _Refusal(HTTPStatus.BAD_REQUEST, "malformed chunk") from None
    return bytes(body)


def _too_large(limit: int) -> _Refusal:
    return _Refusal(
        HTTPStatus.REQUEST_ENTITY_TOO_LARGE, f"the body is larger than {limit} bytes"
    )


def _method_not_allowed(request: _Request, allowed: str) -> _Refusal:
    return _Refusal(
        HTTPStatus.METHOD_NOT_ALLOWED,
        f"{request.method} is not allowed here",
        headers={"Allow": allowed},
    )


def _accepted(request: _Request) -> set[str]:
    # media ranges, without those that q=0 rules out
    accept = request.headers.get("accept")
    if accept is None:
        return {"*/*"}
    ranges = set()
    for item in accept.lower().split(","):
        media_range, *parameters = (part.strip() for part in item.split(";"))
        if not any(re.fullmatch(r"q=0(\.0*)?", each) for each in parameters):
            ranges.add(media_range)
    return ranges


async def _until_gone(reader: asyncio.StreamReader) -> None:
    # what else the client sends is not read as another request
    with suppress(OSError):
        while await reader.read(_MAX_HEADER_BYTES):
            pass


# metadata


def _params(message: Any) -> dict[str, Any]:
    params = message.get("params") if isinstance(message, dict) else None
    return params if isinstance(params, dict) else {}


def _meta(message: Any) -> dict[str, Any]:
    meta = _params(message).get("_meta")
    return meta if isinstance(meta, dict) else {}


def _check_metadata(
    request: _Request, message: Any, version: str | None
) -> dict[str, Any] | None:
    # an error response if the headers are wrong or contradict the message, since a
    # proxy may have judged the request by them. missing ones are tolerated
    def refuse(code: int, text: str, data: Any = None) -> dict[str, Any]:
        request_id = message.get("id") if isinstance(message, dict) else None
        response = error_response(request_id, code, text, data)
        if not isinstance(request_id, str | int):
            del response["id"]
        return response

    for each in message if isinstance(message, list) else [message]:
        meta = _meta(each)
        if PROTOCOL_VERSION_KEY not in meta:
            continue
        named = meta[PROTOCOL_VERSION_KEY]
        if not isinstance(named, str):
            return refuse(
                INVALID_PARAMS, f"_meta.{PROTOCOL_VERSION_KEY} must be a string"
            )
        if version is not None and named != version:
            return refuse(
                HEADER_MISMATCH,
                f"Header mismatch: MCP-Protocol-Version header value '{version}' does "
                f"not match body value '{named}'",
            )
    if version is not None and version not in PROTOCOL_VERSIONS:
        return refuse(*unsupported_version(version))
    if isinstance(message, list):
        if version not in _BATCH_VERSIONS:
            return refuse(INVALID_REQUEST, f"{version} has no batches")
        return None
    if not isinstance(message, dict):
        return None
    params = _params(message)
    for header, value in (
        ("Mcp-Method", message.get("method")),
        ("Mcp-Name", params.get("name", params.get("uri"))),
    ):
        given = request.headers.get(header.lower())
        if given is not None and _decode_header(given) != value:
            return refuse(
                HEADER_MISMATCH,
                f"Header mismatch: {header} header value '{given}' does not match "
                f"body value '{value}'",
            )
    return None


def _decode_header(value: str) -> str | None:
    # how a value that a header cannot hold is sent
    encoded = re.fullmatch(r"=\?base64\?(.*)\?=", value)
    if encoded is None:
        return value
    try:
        return base64.b64decode(encoded[1], validate=True).decode()
    except (binascii.Error, ValueError):
        return None


def _with_version(message: Any, version: str | None) -> Any:
    # a request may name its version in the header alone
    if (
        version is None
        or not isinstance(message, dict)
        or not isinstance(message.get("params"), dict | None)
        or not isinstance(_params(message).get("_meta"), dict | None)
    ):
        return message
    meta = {PROTOCOL_VERSION_KEY: version, **_meta(message)}
    return {**message, "params": {**_params(message), "_meta": meta}}


def _is_long(message: Any) -> bool:
    if not isinstance(message, dict) or "id" not in message:
        return False
    name = _params(message).get("name")
    return (
        message.get("method") == "tools/call"
        and isinstance(name, str)
        and name in _LONG_TOOLS
    )


# responses


def _status(response: Any, version: str | None) -> HTTPStatus:
    if isinstance(response, list) or "error" not in response:
        return HTTPStatus.OK
    code = response["error"]["code"]
    if code == METHOD_NOT_FOUND and version in LEGACY_PROTOCOL_VERSIONS:
        # there, 404 says that the session is over. codex asks for resources whether or
        # not a server has any, and must not give up on this one
        return HTTPStatus.OK
    return _ERROR_STATUS.get(code, HTTPStatus.OK)


def _write_head(
    writer: asyncio.StreamWriter, status: HTTPStatus, headers: Mapping[str, str]
) -> None:
    lines = [
        f"HTTP/1.1 {status.value} {status.phrase}",
        *(f"{name}: {value}" for name, value in headers.items()),
        "Connection: close",
    ]
    writer.write("\r\n".join(lines).encode("latin-1") + b"\r\n\r\n")


async def _respond(
    writer: asyncio.StreamWriter,
    status: HTTPStatus,
    body: bytes = b"",
    headers: Mapping[str, str] | None = None,
    *,
    head_only: bool = False,
) -> None:
    content = {"Content-Type": "application/json"} if body else {}
    _write_head(
        writer,
        status,
        {**content, "Content-Length": str(len(body)), **(headers or {})},
    )
    if not head_only:
        writer.write(body)
    await writer.drain()
