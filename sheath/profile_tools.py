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
import shlex
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal
from urllib.parse import parse_qsl, unquote, urlsplit, urlunsplit

from .paths import PathEscapesRootError, safe_path
from .profile_tables import Choice, Key, MapOf, Problem, Table, _join
from .trust import _OWN_LABELS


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
    # Of the server's tools, by its own names for them: those trusted, and the references of rules.
    trusted_tools: tuple[str, ...] = ()
    trust_rules: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        for name in ("env", "headers", "trust_rules"):
            object.__setattr__(self, name, _frozen_map(getattr(self, name)))



_REF_PATTERN = r"[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*:[A-Za-z_][A-Za-z0-9_]*"
_REF_HINT = 'a "module:attr" reference, such as "mypkg.clients:make_client"'

# Trust goes by exact names, so what looks like a pattern is refused: it would match nothing.
_TOOL_NAME = r"[^*?\s]+"
_TOOL_NAME_HINT = "the exact name of one tool (patterns are not supported)"


def _trust_rules_key(tools: str) -> Key:
    return Key(MapOf(
        Key(str, pattern=_REF_PATTERN, pattern_hint=_REF_HINT,
            doc="A function that takes a call's arguments as a dict; the result is trusted only "
                "if it returns True."),
        name_pattern=_TOOL_NAME, name_hint=_TOOL_NAME_HINT),
        doc=f"Rules that decide for each call whether its result is trusted, by the name of "
            f"{tools}; a tool with a rule is judged by it alone.")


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
    "trusted_tools": Key(tuple[str, ...], pattern=_TOOL_NAME, pattern_hint=_TOOL_NAME_HINT,
                         doc="Tools of the server whose results are trusted, so the content "
                             "screen does not scan them; the server's own names, without "
                             "tool_name_prefix."),
    "trust_rules": _trust_rules_key("a tool of the server, without tool_name_prefix"),
})
TOOLS_TABLE = Table(doc="Python tools the agent gets.", keys={
    "python": Key(tuple[str, ...], pattern=_REF_PATTERN, pattern_hint=_REF_HINT,
                  doc='Tool functions, each "module:attr"; "tools.<x>:attr" is the profile\'s '
                      "own tools/ package."),
    "trusted": Key(tuple[str, ...], pattern=_TOOL_NAME, pattern_hint=_TOOL_NAME_HINT,
                   doc="Names of tools in python whose results are trusted, so the content "
                       "screen does not scan them."),
    "trust_rules": _trust_rules_key("a tool in python"),
})
TOOLS_KEY = Key(TOOLS_TABLE)
MCP_KEY = Key(MapOf(Key(MCP_SERVER), name_pattern=_SERVER_NAME,
                    name_hint="a letter, then up to 63 letters, digits, _ or -",
                    doc="MCP servers, by name."),
              doc="MCP servers the agent can use; each is a table named for the server.")


_CREDENTIAL_WORDS = frozenset({"token", "secret", "password", "passwd", "pwd", "auth",
                               "authorization", "bearer", "oauth", "userpass", "credential",
                               "credentials", "apikey"})
# URL query or fragment parameters that carry a key whatever else they say: Azure Functions'
# code, Google's key, a signed URL's sig / signature.
_URL_SECRET_PARAMS = frozenset({"key", "code", "sig", "signature"})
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


def _param_is_credential(name: str, value: str) -> bool:
    """Whether a URL query or fragment parameter (decoded) carries a credential: by its name
    (a credential's, or ``key``, ``code``, ``sig``, ``signature``), or by its value's shape."""
    return (_name_is_credential(name) or name.lower() in _URL_SECRET_PARAMS
            or _looks_like_credential("", value))


def _url_has_credentials(url: str) -> bool:
    """User info, or a query or fragment parameter that carries a credential
    (``_param_is_credential``). A credential in the path cannot be told from any other path
    segment and is not detected."""
    parts = urlsplit(url)
    return bool(parts.username or parts.password
                or any(_param_is_credential(k, v) for k, v in parse_qsl(parts.query))
                or any(_param_is_credential(k, v) for k, v in parse_qsl(parts.fragment)))


def _redact_url(url: str) -> str:
    """``url`` with its user info shown as ``***`` and the value of each query or fragment
    parameter that carries a credential (by its name, or its value's shape) replaced by
    ``***``; anything else as written. Note: a
    credential in a URL path is not detected; keep secrets in env (or a header)."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return "***"
    netloc = parts.netloc
    if "@" in netloc:
        netloc = "***@" + netloc.rpartition("@")[2]
    query, fragment = _redact_params(parts.query), _redact_params(parts.fragment)
    if (netloc, query, fragment) == (parts.netloc, parts.query, parts.fragment):
        return url
    return urlunsplit((parts.scheme, netloc, parts.path, query, fragment))


def _redact_params(text: str) -> str:
    """``a=1&token=x`` with the value of each parameter that carries a credential (by its
    name or its value's shape: ``_param_is_credential``) as ``***``."""
    if not text:
        return text
    pairs = [p.partition("=") for p in text.split("&")]

    def secret(k: str, v: str) -> bool:
        return _param_is_credential(unquote(k.replace("+", " ")), unquote(v.replace("+", " ")))

    if not any(secret(k, v) for k, _, v in pairs):
        return text
    return "&".join(k + (sep and "=" + ("***" if secret(k, v) else v)) for k, sep, v in pairs)


def _dotenv_names() -> set[str]:
    """The variable names ``./.env`` sets, parsed by python-dotenv exactly as the build reads
    the file (names only: each value is dropped as soon as it is parsed). A name with no value
    (a bare ``NAME`` line) is not set, as at build time."""
    from ._dotenv import dotenv_values

    try:
        return {name for name, value in dotenv_values().items() if value is not None}
    except (OSError, UnicodeDecodeError):
        return set()


def _is_local_ref(ref: str) -> bool:
    """Whether ``module:attr`` names the profile's own ``tools`` package."""
    module = ref.partition(":")[0]
    return module == "tools" or module.startswith("tools.")


_HEADER_ITEM = re.compile(r"(?P<name>[A-Za-z0-9_-]+):(?P<space>\s*)(?P<value>\S.*)", re.DOTALL)
# Each takes a NAME=value / Name: value. Long flags match in any case; short ones only as
# written (python's -E and -h, help, take no value).
_VALUE_FLAGS_LONG = ("--env", "--header")
_VALUE_FLAGS_SHORT = ("-e", "-H")
# Each takes user[:password]: the part after the first ":" is redacted.
_USER_FLAGS_LONG = ("--user",)
_USER_FLAGS_SHORT = ("-u",)
_BARE_FLAG = re.compile(r"--?[A-Za-z0-9][A-Za-z0-9_-]*")   # a flag alone, nothing joined to it
_REDACTED = "***"
_URL_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://.*", re.DOTALL)  # a token: may hold spaces


def _is_flag(arg: str, long: tuple[str, ...], short: tuple[str, ...]) -> bool:
    return arg.lower() in long or arg in short


def _redact_userpass(item: str) -> str:
    """``user:password`` with the password as ``***``; the whole item when the user part is
    itself a credential (a token given as the user name, as GitHub's ``<token>:x-oauth-basic``
    is); any other item as it is. Fail safe: any item with a ``:`` and something after it is
    taken as ``user:password``, a path or a URL too (``C:***``, ``https:***``)."""
    user, sep, password = item.partition(":")
    if _looks_like_credential("", user):
        return _REDACTED
    return user + ":" + _REDACTED if sep and password else item


def _redact_flag_value(item: str) -> str:
    """The item after an env or header flag: its name kept, its value (after the first ``=`` or
    ``:``) as ``***``, whatever the name; the whole item when it has no name."""
    seps = [i for i in (item.find("="), item.find(":")) if i > 0]
    if not seps:
        return _REDACTED
    at = min(seps)
    if not item[at + 1:].strip():
        return item              # NAME= with no value carries nothing
    return item[:at] + ("=" if item[at] == "=" else ": ") + _REDACTED


def _redact_token(token: str) -> str | None:
    """A free token with its credential replaced by ``***``, or ``None`` when it has none: a
    URL's credentials (``_redact_url``: its user info, a credential parameter's value), as the
    token or as the value of ``NAME=url``; the value of ``NAME=value`` where the name is a
    credential's; a token-shaped token; or a token-shaped value."""
    name, sep, value = token.partition("=")
    assignment = bool(sep and name and value)
    if _URL_TOKEN.fullmatch(token) and (red := _redact_url(token)) != token:
        return red
    if assignment and _URL_TOKEN.fullmatch(value) and (red := _redact_url(value)) != value:
        return name + "=" + red
    if assignment and _name_is_credential(name):
        return name + "=" + _REDACTED
    if not token.startswith("-") and _looks_like_credential("", token):
        return _REDACTED            # before the next test: base64 padding is not an "="
    if assignment and _looks_like_credential("", value):
        return name + "=" + _REDACTED
    return None


def _redact_free(item: str) -> str:
    """An item that follows no value-carrying flag, with each credential token redacted. The
    item is split as a shell would (``TOKEN="a b"`` is one token, redacted whole), and its
    tokens get the argument rules, so a flag inside it counts (``-c "curl -H 'Authorization:
    Bearer x'"``); when it does not parse, by whitespace, and everything after a redacted
    ``=`` goes."""
    try:
        tokens = shlex.split(item, posix=True)
    except ValueError:
        out = []
        for part in re.split(r"(\s+)", item):
            red = _redact_token(part) if part and not part.isspace() else None
            if red is not None and red.endswith("=" + _REDACTED):
                out.append(red)
                break               # an unbalanced quote may carry the value to the end
            out.append(part if red is None else red)
        return "".join(out)
    if len(tokens) == 1:
        red = _redact_token(tokens[0])
        return item if red is None else red
    reds = _redacted_args(tokens, _free=_token_or_itself)
    if reds == tokens:
        return item
    return " ".join(shlex.quote(t) if r == t else (shlex.quote(r) if re.search(r"\s", r) else r)
                    for t, r in zip(tokens, reds))


def _token_or_itself(token: str) -> str:
    """One shell token of an item, as a free token: whole, never split again."""
    red = _redact_token(token)
    return token if red is None else red


def _redacted_args(args: tuple[str, ...] | list[str], *,
                   _free: Any = None) -> list[str]:
    """``args`` with every literal credential replaced by ``***``, the rest of its item kept.

    - After a value-carrying flag (``-e``, ``-H``, and ``--env``, ``--header`` in any case) the
      item's value is redacted whatever its name (``MODE=***``, ``Accept: ***``), the whole
      item when it has no ``=`` or ``:`` (``-H "Bearer x"``). After ``-u`` or ``--user``, the
      part after the first ``:`` (``bob:***``), or the whole item when the user part is itself
      token-shaped (``<token>:x-oauth-basic``). Any item there with a ``:`` counts, a path or
      a URL too; one without (``API_KEY=x``, ``--token=x``) gets the rules below. After a flag whose name is a credential's
      (``--password``), the whole item.
    - A joined ``--flag=rest``, ``-eNAME=value``, ``-HName: value`` or ``-uuser:password`` is
      treated as ``rest`` after its flag.
    - Anywhere else: a ``Name: value`` item whose name is a credential's, and each free token
      (split as a shell would) that is ``NAME=value`` with a credential's name, token-shaped,
      or has a token-shaped value. A free item of several tokens gets these same rules, token
      by token (``-c "srv --password x"``).

    A deliberate trade: a harmless value after an env or header flag is redacted and noticed
    too, so that no secret reaches the lock. ``_credential_args`` notices exactly these."""
    free = _free or _redact_free
    return [_redacted_item(arg, args[i - 1] if i else "", free)
            for i, arg in enumerate(args)]


def _redacted_item(arg: str, prev: str, free: Any) -> str:
    """One item of ``_redacted_args``, given the item before it. An item after a user flag that
    ``_redact_userpass`` leaves as it is gets the other rules, as any item does."""
    flag, eq, rest = arg.partition("=")
    header = _HEADER_ITEM.fullmatch(arg)
    if _is_flag(prev, _VALUE_FLAGS_LONG, _VALUE_FLAGS_SHORT):
        return _redact_flag_value(arg)
    if _is_flag(prev, _USER_FLAGS_LONG, _USER_FLAGS_SHORT):
        red = _redact_userpass(arg)
        if red != arg:
            return red
    if arg and _BARE_FLAG.fullmatch(prev) and _name_is_credential(prev):
        return _REDACTED
    if arg.startswith("--") and eq:
        if _is_flag(flag, _VALUE_FLAGS_LONG, ()):
            return flag + "=" + _redact_flag_value(rest)
        if _is_flag(flag, _USER_FLAGS_LONG, ()):
            red = _redact_userpass(rest)
            return flag + "=" + (red if red != rest else _redacted_item(rest, "", free))
        if _name_is_credential(flag) and rest:
            return flag + "=" + _REDACTED
        return flag + "=" + free(rest)
    if len(arg) > 2 and arg[:2] in _VALUE_FLAGS_SHORT:
        return arg[:2] + _redact_flag_value(arg[2:])
    if len(arg) > 2 and arg[:2] in _USER_FLAGS_SHORT:
        red = _redact_userpass(arg[2:])
        return arg[:2] + (red if red != arg[2:] else _redacted_item(arg[2:], "", free))
    if header and _name_is_credential(header["name"]):
        return header["name"] + ": " + _REDACTED
    return free(arg)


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


def _check_code_ref(ref: str, root: Path, *, file: str, key: str,
                    use: str = "") -> tuple[Problem | None, Problem | None]:
    """The problem and the notice about a reference to code at ``key``. Runs no code."""
    error = _check_tool_ref(ref, root)
    if error is not None:
        return Problem(file, key, f"{json.dumps(ref)} {error[0]}", error[1]), None
    if _is_local_ref(ref):
        return None, None
    return None, Problem(
        file, key, f"{json.dumps(ref)} is code outside this folder{use}; it runs on the host, "
        "outside the sandbox.", "name only code you trust; keep the profile's own tools in tools/.")


def _check_trust(table: Mapping[str, Any], trusted_key: str, *, root: Path, file: str, base: str
                 ) -> tuple[list[tuple[str, str]], list[Problem], list[Problem]]:
    """The names in the list ``trusted_key`` and in ``trust_rules`` of the table at ``base``, each
    with its key, and the problems and notices about the rules' references."""
    problems, notices = [], []
    names = [(name, f"{_join(base, trusted_key)}[{i}]")
             for i, name in enumerate(table.get(trusted_key, ()))]
    for name, ref in table.get("trust_rules", {}).items():
        key = _join(_join(base, "trust_rules"), name)
        names.append((name, key))
        problem, notice = _check_code_ref(ref, root, file=file, key=key)
        problems += [problem] if problem else []
        notices += [notice] if notice else []
    return names, problems, notices


def added_later(key: str, by: str = "the host") -> str:
    """What the trust at ``key`` still does if no tool of the profile has the name: a tool given
    for one call joins the profile's, a server can add one, and both are known by their name."""
    return f"a tool {by} adds under it would be " + (
        "judged by this rule." if "trust_rules" in key else "trusted.")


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
        problem, notice = _check_code_ref(ref, root, file=file, key=key,
                                          use=" that the model can call")
        if problem is None:
            refs.append(ref)
        else:
            problems.append(problem)
        if notice is not None:
            notices.append(notice)

    names, found, noticed = _check_trust(tools_table or {}, "trusted", root=root, file=file,
                                         base=tools_key)
    problems += found
    notices += noticed
    for name, key in names:
        if name in _OWN_LABELS:
            problems.append(Problem(
                file, key, f"{json.dumps(name)} is a tool of sheath's own, and its trust is "
                "fixed.", f"remove it; name only tools that {python_key} adds."))
        elif not (tools_table or {}).get("python"):
            # Only this is sure: a tool can have another name than its reference. Session warns
            # of the names that no tool turns out to have.
            notices.append(Problem(
                file, key, f"{json.dumps(name)}: this file's {python_key} names no tool; "
                + added_later(key),
                f"add the tool to {python_key}, or remove this."))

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
        names, found, noticed = _check_trust(raw, "trusted_tools", root=root, file=file,
                                             base=base)
        problems += found
        if raw.get("allowed_tools") is not None:
            problems += [Problem(
                file, key, f"{json.dumps(tool)} is not in this server's allowed_tools, so the "
                "agent does not have it.", "write the server's own name of the tool in both, or "
                "remove it here.") for tool, key in names if tool not in raw["allowed_tools"]]
        if len(problems) > before:
            continue

        notices += noticed
        prefix = (raw.get("tool_name_prefix") or "").rstrip("_.-") + "_"   # as MAF joins it
        notices += [Problem(
            file, key, f"{json.dumps(tool)} starts with this server's tool_name_prefix; the names "
            "here are the server's own, without it.", "remove the prefix from the name, unless "
            "the server itself calls the tool that.") for tool, key in names
            if prefix != "_" and tool.startswith(prefix)]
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
            request_timeout=raw.get("request_timeout"), description=raw.get("description"),
            trusted_tools=raw.get("trusted_tools", ()), trust_rules=raw.get("trust_rules", {}))
    return tuple(refs), servers, problems, notices
