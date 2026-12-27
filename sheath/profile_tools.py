"""Tool references and MCP server declarations in a profile, checked without running code.

``parse_tools_and_mcp`` checks one file's ``[tools]`` table and ``[mcp]`` map: a reference must
name something that exists, a server must be well formed, and no problem or notice ever contains
a value from an ``env`` or ``headers`` table.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal
from urllib.parse import parse_qsl, urlsplit

from .paths import PathEscapesRootError, safe_path
from .profile_tables import Choice, Key, MapOf, Problem, Table, _join


@dataclass(frozen=True)
class EnvRef:
    """A secret read from the environment (or ``./.env``) when the server starts."""

    name: str


def _frozen_map(value: Mapping[str, Any]) -> Mapping[str, Any]:
    return MappingProxyType(dict(value))


@dataclass(frozen=True)
class McpSpec:
    """One ``[mcp.<name>]`` server: a stdio command or a streamable-HTTP URL."""

    name: str
    transport: Literal["stdio", "http"]
    command: str | None = None
    args: tuple[str, ...] = ()
    env: Mapping[str, str | EnvRef] = field(default_factory=lambda: MappingProxyType({}))
    url: str | None = None
    headers: Mapping[str, str | EnvRef] = field(default_factory=lambda: MappingProxyType({}))
    allowed_tools: tuple[str, ...] | None = None
    tool_name_prefix: str | None = None
    request_timeout: int | None = None
    description: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "env", _frozen_map(self.env))
        object.__setattr__(self, "headers", _frozen_map(self.headers))



_REF_PATTERN = r"[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*:[A-Za-z_][A-Za-z0-9_]*"
_REF_HINT = 'a "module:attr" reference, such as "mypkg.clients:make_client"'

_SERVER_NAME = r"[A-Za-z][A-Za-z0-9_-]{0,63}"
_SECRET_FIX = 'write it as a string, or as { env = "NAME" } to read it from the environment.'
# ``{ env = "NAME" }``: a value read from the environment (or ./.env) when it is needed.
ENV_REF_TABLE = Table(doc="A value read from the environment, or from ./.env.", keys={
    "env": Key(str, required=True, pattern=r"[A-Za-z_][A-Za-z0-9_]*",
               pattern_hint="an environment variable name (letters, digits and _)",
               doc="The environment variable to read.")})
_SECRET_VALUE = Key(Choice((str, ENV_REF_TABLE)), fix=_SECRET_FIX)

MCP_SERVER = Table(doc="An MCP server: set command (stdio) or url (streamable HTTP).", keys={
    "command": Key(str, doc="The program that starts a stdio server."),
    "args": Key(tuple[str, ...], doc="Arguments for command."),
    "env": Key(MapOf(_SECRET_VALUE, doc="Environment for the server process."),
               doc="Environment for the server process; a value is a string or "
                   '{ env = "NAME" }.'),
    "url": Key(str, doc="The http(s) URL of a streamable-HTTP server."),
    "headers": Key(MapOf(_SECRET_VALUE, doc="Request headers."),
                   doc='Request headers; a value is a string or { env = "NAME" }.'),
    "allowed_tools": Key(tuple[str, ...], nonempty=True,
                         doc="Expose only these tools of the server."),
    "tool_name_prefix": Key(str, doc="Prefix for the names of the server's tools."),
    "request_timeout": Key(int, doc="Seconds to wait for a server response."),
    "description": Key(str, doc="What the server is for."),
})
TOOLS_TABLE = Table(doc="Python tools the agent gets.", keys={
    "python": Key(tuple[str, ...], pattern=_REF_PATTERN, pattern_hint=_REF_HINT,
                  doc='Tool functions, each "module:attr"; "tools.<x>:attr" is the profile\'s '
                      "own tools/ package."),
})
TOOLS_KEY = Key(TOOLS_TABLE)
MCP_KEY = Key(MapOf(Key(MCP_SERVER), name_pattern=_SERVER_NAME,
                    name_hint="a letter, then up to 63 letters, digits, _ or -",
                    doc="MCP servers, by name."),
              doc="MCP servers the agent can use; each is a table named for the server.")


_CREDENTIAL_WORDS = frozenset({"token", "secret", "password", "passwd", "auth", "authorization",
                               "credential", "credentials", "apikey"})
_CREDENTIAL_PREFIXES = ("sk-", "ghp_", "gho_", "xoxb-", "xoxp-", "AKIA")
_LONG_TOKEN = re.compile(r"[A-Za-z0-9+/=_-]{32,}")


def _name_is_credential(name: str) -> bool:
    """Whether a key names a credential, by whole words: ``API_KEY``, ``X-Auth-Token``,
    ``GITHUB_TOKEN`` and ``AUTH_MODE`` match (``auth`` is a word of the last, so it is noticed
    too: the notice is advisory and never shows a value); ``AUTHOR`` does not."""
    words = [w.lower() for w in re.split(r"[^A-Za-z0-9]+|(?<=[a-z0-9])(?=[A-Z])", name) if w]
    return (any(w in _CREDENTIAL_WORDS for w in words)
            or any(a == "api" and b == "key" for a, b in zip(words, words[1:])))


def _looks_like_credential(name: str, value: str) -> bool:
    return bool(_name_is_credential(name) or value.startswith(_CREDENTIAL_PREFIXES)
                or _LONG_TOKEN.fullmatch(value))


def _url_has_credentials(url: str) -> bool:
    """User info, or a query or fragment parameter that names a credential. A credential in
    the path cannot be told from any other path segment and is not detected."""
    parts = urlsplit(url)
    return bool(parts.username or parts.password
                or any(_name_is_credential(k) for k, _ in parse_qsl(parts.query))
                or any(_name_is_credential(k) for k, _ in parse_qsl(parts.fragment)))


def _dotenv_names() -> set[str]:
    """The variable names ``./.env`` sets, parsed by python-dotenv exactly as the build reads
    the file (names only: each value is dropped as soon as it is parsed). A name with no value
    (a bare ``NAME`` line) is not set, as at build time."""
    from dotenv import dotenv_values

    try:
        return {name for name, value in dotenv_values(".env").items() if value is not None}
    except (OSError, UnicodeDecodeError):
        return set()


def _is_local_ref(ref: str) -> bool:
    """Whether ``module:attr`` names the profile's own ``tools`` package."""
    module = ref.partition(":")[0]
    return module == "tools" or module.startswith("tools.")


_HEADER_ITEM = re.compile(r"(?P<name>[A-Za-z0-9_-]+):(?P<space>\s*)(?P<value>\S.*)", re.DOTALL)
_HEADER_FLAGS = ("--header", "-H")
_REDACTED = "***"


def _redact_token(token: str) -> str:
    """One whitespace-free token, with a credential in it replaced by ``***``: the value of
    ``NAME=value`` or ``--name=value`` where the name is a credential's or the value is
    token-shaped, or the whole token when it is token-shaped itself."""
    name, sep, value = token.partition("=")
    assignment = bool(sep and name and value)
    if assignment and _name_is_credential(name):
        return name + "=" + _REDACTED
    if not token.startswith("-") and _looks_like_credential("", token):
        return _REDACTED            # before the next test: base64 padding is not an "="
    if assignment and _looks_like_credential("", value):
        return name + "=" + _REDACTED
    return token


def _redacted_args(args: tuple[str, ...] | list[str]) -> list[str]:
    """``args`` with every literal credential replaced by ``***``, keeping the rest of its item
    (``GITHUB_TOKEN=***``, ``Authorization: ***``). Flagged: the value of a ``Header: value``
    item after ``--header``/``-H`` or of one whose name is a credential's; the item after a
    ``--name`` flag that names a credential; and, in each whitespace-separated token of an
    item, a ``NAME=value`` value whose name is a credential's or that is token-shaped, or a
    token-shaped token. The lock writes these; ``_credential_args`` notices them."""
    out = []
    for i, arg in enumerate(args):
        prev = args[i - 1] if i else ""
        header = _HEADER_ITEM.fullmatch(arg)
        if header and (prev in _HEADER_FLAGS or _name_is_credential(header["name"])):
            out.append(header["name"] + ":" + (header["space"] or " ") + _REDACTED)
        elif (arg and not arg.startswith("-") and prev.startswith("-") and "=" not in prev
              and _name_is_credential(prev)):
            out.append(_REDACTED)
        else:
            out.append("".join(part if part.isspace() or not part else _redact_token(part)
                               for part in re.split(r"(\s+)", arg)))
    return out


def _credential_args(args: tuple[str, ...] | list[str]) -> list[int]:
    """Indexes of ``args`` that hold a literal credential: those ``_redacted_args`` changes."""
    return [i for i, (a, b) in enumerate(zip(args, _redacted_args(args))) if a != b]


def _check_tool_ref(ref: str, root: Path) -> tuple[str, str] | None:
    """``(message, fix)`` when the reference cannot be right, else ``None``. Runs no code."""
    module = ref.partition(":")[0]
    parts = module.split(".")
    if parts[0] == "tools":
        base = Path(*parts)
        try:
            package = safe_path(root, "tools/__init__.py")
            candidates = [safe_path(root, f"{base}.py"), safe_path(root, f"{base}/__init__.py")]
        except PathEscapesRootError:
            return ("resolves outside the profile folder.",
                    "keep tools/ inside the profile folder (no links out of it).")
        if not package.is_file():
            return ("names the profile's own tools package, but tools/__init__.py does not "
                    "exist.", "create tools/__init__.py (it may be empty).")
        if len(parts) > 1 and not any(c.is_file() for c in candidates):
            return (f"has no module file: neither {base.as_posix()}.py nor "
                    f"{base.as_posix()}/__init__.py exists in the profile folder.",
                    "create the module, or correct the name.")
        return None
    try:
        found = importlib.util.find_spec(parts[0]) is not None
    except (ImportError, ValueError, AttributeError):
        found = False
    if not found:
        return ("is not importable in this environment.",
                "install it, or check the spelling.")
    return None


def parse_tools_and_mcp(tools_table: Mapping[str, Any] | None,
                        mcp_table: Mapping[str, Any] | None, *, root: Path, file: str,
                        tools_key: str = "tools", mcp_key: str = "mcp",
                        ) -> tuple[tuple[str, ...], dict[str, McpSpec], list[Problem],
                                   list[Problem]]:
    """Check the tool references and MCP servers one file declares, without running code or
    opening a connection.

    ``tools_table`` and ``mcp_table`` are the checked values of the file's ``[tools]`` table and
    ``[mcp]`` map, found at ``tools_key`` and ``mcp_key``; ``root`` is the profile folder (where
    ``tools/`` lives). Returns ``(references that passed, servers that passed, problems,
    notices)``; problems name ``file`` and a key relative to it. No problem or notice contains
    a value from an ``env`` or ``headers`` table.
    """
    problems: list[Problem] = []
    notices: list[Problem] = []

    refs: list[str] = []
    python_key = _join(tools_key, "python")
    for i, ref in enumerate((tools_table or {}).get("python", ())):
        key = f"{python_key}[{i}]"
        error = _check_tool_ref(ref, root)
        if error is None:
            refs.append(ref)
            if not _is_local_ref(ref):
                notices.append(Problem(
                    file, key, f"{json.dumps(ref)} is code outside this folder that the model "
                    "can call; it runs on the host, outside the sandbox.",
                    "name only code you trust; keep the profile's own tools in tools/."))
        else:
            problems.append(Problem(file, key, f"{json.dumps(ref)} {error[0]}", error[1]))

    servers: dict[str, McpSpec] = {}
    dotenv: set[str] | None = None
    for name, raw in (mcp_table or {}).items():
        base = _join(mcp_key, name)
        before = len(problems)
        has_command, has_url = "command" in raw, "url" in raw
        if has_command == has_url:
            problems.append(Problem(
                file, base, "must set exactly one of command (a stdio server) or url (an HTTP "
                "server).", "set command for a program, or url for a streamable-HTTP server."))
        if has_url:
            url_key = _join(base, "url")
            try:
                parts = urlsplit(raw["url"])
                scheme, hostname = parts.scheme.lower(), parts.hostname
            except ValueError:
                scheme = hostname = None   # malformed (e.g. a bad IPv6 host); never echoed
                problems.append(Problem(file, url_key, "is not a valid URL.",
                                        "write a URL such as https://host/path."))
            if scheme is None:
                pass
            elif scheme in ("ws", "wss"):
                problems.append(Problem(file, url_key, "WebSocket MCP servers are not "
                                        "supported yet.", "use a streamable-HTTP http(s) URL."))
            elif scheme not in ("http", "https") or not hostname:
                problems.append(Problem(
                    file, url_key, "must be an http or https URL"
                    + (f" (the scheme is {scheme!r})." if scheme else "."),
                    "write a URL such as https://host/path."))
            for other in ("args", "env"):
                if other in raw:
                    problems.append(Problem(file, _join(base, other),
                                            "applies only to a stdio server (command), not url.",
                                            f"remove {other}, or use command instead of url."))
        if has_command and "headers" in raw:
            problems.append(Problem(file, _join(base, "headers"),
                                    "applies only to an HTTP server (url), not command.",
                                    "remove headers, or use url instead of command."))
        if "request_timeout" in raw and raw["request_timeout"] <= 0:
            problems.append(Problem(file, _join(base, "request_timeout"),
                                    "must be a positive number of seconds.",
                                    "set it to a positive integer, e.g. 30."))
        if len(problems) > before:
            continue

        notices.append(Problem(
            file, base, ("runs its command as a program on the host, outside the sandbox, and "
                         if has_command else "")
            + "makes its own network calls, which the egress guard does not filter.",
            "declare only servers you trust, and set allowed_tools to the tools needed."))
        for i in _credential_args(raw.get("args", ())):
            notices.append(Problem(
                file, f"{_join(base, 'args')}[{i}]",
                "looks like a credential written into the file.",
                'pass it through env instead: env = { NAME = { env = "NAME" } }, with the '
                "server reading NAME, and set NAME in the environment or in ./.env."))
        if has_url and _url_has_credentials(raw["url"]):
            notices.append(Problem(
                file, _join(base, "url"),
                "contains what looks like a credential (user info, or a secret query "
                "parameter).",
                "move it to a header: headers = { Authorization = { env = \"NAME\" } }."))
        for table_name in ("env", "headers"):
            for entry, value in raw.get(table_name, {}).items():
                key = _join(_join(base, table_name), entry)
                if isinstance(value, dict):
                    var = value["env"]
                    if var not in os.environ:
                        if dotenv is None:
                            dotenv = _dotenv_names()
                        if var not in dotenv:
                            notices.append(Problem(
                                file, key, f"{var} is not set in this environment; the server "
                                "will fail to start.",
                                f"export {var}, or add it to ./.env."))
                elif _looks_like_credential(entry, value):
                    notices.append(Problem(
                        file, key, "looks like a credential written into the file.",
                        'reference it as { env = "NAME" } instead, and set NAME in the '
                        "environment or in ./.env."))
        servers[name] = McpSpec(
            name=name, transport="stdio" if has_command else "http",
            command=raw.get("command"), args=raw.get("args", ()),
            env={k: EnvRef(v["env"]) if isinstance(v, dict) else v
                 for k, v in raw.get("env", {}).items()},
            url=raw.get("url"),
            headers={k: EnvRef(v["env"]) if isinstance(v, dict) else v
                     for k, v in raw.get("headers", {}).items()},
            allowed_tools=raw.get("allowed_tools"), tool_name_prefix=raw.get("tool_name_prefix"),
            request_timeout=raw.get("request_timeout"), description=raw.get("description"))
    return tuple(refs), servers, problems, notices
