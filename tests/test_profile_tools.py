"""Tool references and MCP server declarations in a profile (declaration and offline checks)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from profile_helpers import write_profile

from sheath.profiles import (EnvRef, McpSpec, Problem, ProfileError, load_profile,
                             parse_tools_and_mcp)

BASE = 'format = 1\n[agent]\nname = "a"\n[model]\nname = "gpt-6.1-sol"\n'
SECRET = "sk-live-abcdef0123456789"


def _load(tmp_path: Path, extra: str = "", files: dict[str, str] | None = None):
    return load_profile(write_profile(tmp_path, BASE + extra, files))


def _errors(tmp_path: Path, extra: str = "", files: dict[str, str] | None = None
            ) -> list[Problem]:
    with pytest.raises(ProfileError) as info:
        _load(tmp_path, extra, files)
    return list(info.value.problems)


def _text(problems) -> str:
    return "\n".join(str(p) for p in problems)


TOOLS_PKG = {"tools/__init__.py": "", "tools/stats.py": "def mean(x): ...\n"}


def test_tool_refs_recorded(tmp_path):
    p = _load(tmp_path, '[tools]\npython = ["json:dumps", "tools.stats:mean"]\n', TOOLS_PKG)
    assert p.tools == ("json:dumps", "tools.stats:mean")


def test_no_tools_is_empty(tmp_path):
    p = _load(tmp_path)
    assert p.tools == () and dict(p.mcp) == {}


def test_package_init_reference(tmp_path):
    p = _load(tmp_path, '[tools]\npython = ["tools:f", "tools.sub:g"]\n',
              {"tools/__init__.py": "", "tools/sub/__init__.py": ""})
    assert p.tools == ("tools:f", "tools.sub:g")


@pytest.mark.parametrize("ref, files", [
    ("json.dumps", TOOLS_PKG),
    ("no_such_pkg_xyz:f", TOOLS_PKG),
    ("tools.missing:f", TOOLS_PKG),
    ("tools:f", {}),
])
def test_bad_refs(tmp_path, ref, files):
    problems = _errors(tmp_path, f'[tools]\npython = ["json:dumps", "{ref}"]\n', files)
    [problem] = problems
    assert problem.key == "tools.python[1]"
    assert "item" not in problem.message
    assert "Fix:" in str(problem)
    if ref.startswith("no_such"):
        assert "not importable in this environment" in problem.message
        assert "install it" in problem.fix


def test_local_reference_that_escapes_is_an_error(tmp_path):
    folder = write_profile(tmp_path, BASE + '[tools]\npython = ["tools.evil:f"]\n',
                           {"tools/__init__.py": ""})
    outside = tmp_path / "outside.py"
    outside.write_text("x = 1\n")
    (folder / "tools" / "evil.py").symlink_to(outside)
    with pytest.raises(ProfileError) as info:
        load_profile(folder)
    [problem] = info.value.problems
    assert problem.key == "tools.python[0]"


def test_offline_check_runs_no_code(tmp_path):
    p = _load(tmp_path, '[tools]\npython = ["tools.stats:mean"]\n',
              {"tools/__init__.py": 'raise RuntimeError("imported")\n',
               "tools/stats.py": 'raise RuntimeError("imported")\n'})
    assert p.tools == ("tools.stats:mean",)


def test_unknown_tools_key_is_an_error(tmp_path):
    [problem] = _errors(tmp_path, '[tools]\npyton = ["json:dumps"]\n')
    assert problem.key == "tools.pyton" and '"python"' in problem.fix


def test_stdio_server(tmp_path):
    p = _load(tmp_path, '[mcp.sales]\ncommand = "uv"\nargs = ["run", "sales-mcp"]\n'
                        'env = { SALES_TOKEN = { env = "SALES_TOKEN" }, REGION = "eu" }\n'
                        'allowed_tools = ["query"]\ntool_name_prefix = "sales_"\n'
                        'request_timeout = 30\ndescription = "Sales data"\n')
    spec = p.mcp["sales"]
    assert spec == McpSpec(
        name="sales", transport="stdio", command="uv", args=("run", "sales-mcp"),
        env={"SALES_TOKEN": EnvRef("SALES_TOKEN"), "REGION": "eu"},
        allowed_tools=("query",), tool_name_prefix="sales_", request_timeout=30,
        description="Sales data")
    with pytest.raises(TypeError):
        spec.env["X"] = "y"


def test_http_server(tmp_path):
    p = _load(tmp_path, '[mcp.web]\nurl = "https://mcp.example/x"\n'
                        'headers = { Authorization = { env = "TOK" } }\n')
    spec = p.mcp["web"]
    assert spec.transport == "http" and spec.url == "https://mcp.example/x"
    assert spec.headers == {"Authorization": EnvRef("TOK")}
    assert spec.command is None and spec.args == ()


@pytest.mark.parametrize("body, key, fragment", [
    ('command = "uv"\nurl = "https://x.example"', "mcp.s", "exactly one"),
    ('description = "x"', "mcp.s", "exactly one"),
    ('url = "wss://x.example"', "mcp.s.url", "not supported yet"),
    ('url = "file:///x"', "mcp.s.url", "http"),
    ('url = "https://x.example"\nargs = ["a"]', "mcp.s.args", "stdio"),
    ('command = "uv"\nheaders = { A = "b" }', "mcp.s.headers", "url"),
    ('command = "uv"\nenv = { A = 3 }', "mcp.s.env.A", "got an integer"),
    ('command = "uv"\nenv = { A = { name = "X" } }', "mcp.s.env.A.name", "unknown key"),
    ('command = "uv"\nenv = { A = { env = 3 } }', "mcp.s.env.A.env", "got an integer"),
    ('command = "uv"\nrequest_timeout = 0', "mcp.s.request_timeout", "positive"),
    ('comand = "uv"', "mcp.s.comand", "unknown key"),
])
def test_mcp_shape_errors(tmp_path, body, key, fragment):
    problems = _errors(tmp_path, f"[mcp.s]\n{body}\n")
    assert key in {p.key for p in problems}, _text(problems)
    [match] = [p for p in problems if p.key == key]
    assert fragment in match.message or fragment in match.fix
    assert all("Fix:" in str(p) for p in problems)


def test_typo_suggests_command(tmp_path):
    [problem] = [p for p in _errors(tmp_path, '[mcp.s]\ncomand = "uv"\n')
                 if p.key == "mcp.s.comand"]
    assert 'did you mean "command"?' in problem.fix


def test_bad_server_name(tmp_path):
    problems = _errors(tmp_path, '[mcp."bad name"]\ncommand = "uv"\n')
    assert [p.key for p in problems] == ['mcp."bad name"']


def test_credential_notice_redacts(tmp_path):
    p = _load(tmp_path, f'[mcp.sales]\ncommand = "uv"\nenv = {{ API_KEY = "{SECRET}" }}\n')
    [notice] = [n for n in p.notices if n.key == "mcp.sales.env.API_KEY"]
    assert "{ env =" in notice.fix
    assert SECRET not in _text(p.notices)


@pytest.mark.parametrize("name, value", [
    ("PLAIN", "ghp_abcdef"), ("PLAIN", "AKIAABCDEFG"), ("PLAIN", "xoxb-1"),
    ("PLAIN", "a" * 32), ("MY_TOKEN", "zq9zq9"), ("PASSWD", "zq9zq9"), ("Authorization", "Bearer zq9zq9"),
])
def test_credential_shapes_are_noticed(tmp_path, name, value):
    p = _load(tmp_path, f'[mcp.s]\nurl = "https://x.example"\nheaders = {{ {name} = "{value}" }}\n')
    assert any(n.key == f"mcp.s.headers.{name}" for n in p.notices)
    assert value not in _text(p.notices)


def test_plain_literals_are_not_credentials(tmp_path):
    p = _load(tmp_path, '[mcp.s]\ncommand = "uv"\nenv = { REGION = "eu" }\n')
    assert not [n for n in p.notices if n.key.startswith("mcp.s.env")]


def test_no_problem_contains_a_value(tmp_path):
    cases = [
        f'command = "uv"\nenv = {{ API_KEY = 3, B = {{ name = "{SECRET}" }} }}',
        f'command = "uv"\nenv = {{ B = {{ env = 3, extra = "{SECRET}" }} }}',
        f'command = "uv"\nenv = {{ B = [ "{SECRET}" ] }}',
        f'command = "uv"\nheaders = {{ B = "{SECRET}" }}',
        f'url = "https://x.example"\nheaders = {{ B = {{ k = "{SECRET}" }} }}',
        f'url = "https://x.example"\nheaders = "{SECRET}"',
        f'command = "uv"\nenv = "{SECRET}"',
        f'command = "uv"\nargs = ["{SECRET}"]\nurl = "https://x.example/{SECRET}"',
        f'url = "ws://x.example/{SECRET}"',
        f'url = "ftp://u:{SECRET}@x.example"',
    ]
    for body in cases:
        problems = _errors(tmp_path, f"[mcp.s]\n{body}\n")
        assert SECRET not in _text(problems), body


def test_unset_env_notice(tmp_path, monkeypatch):
    monkeypatch.delenv("SALES_TOKEN_XYZ", raising=False)
    monkeypatch.chdir(tmp_path)
    p = _load(tmp_path, '[mcp.s]\ncommand = "uv"\nenv = { T = { env = "SALES_TOKEN_XYZ" } }\n')
    [notice] = [n for n in p.notices if n.key == "mcp.s.env.T"]
    assert "SALES_TOKEN_XYZ" in notice.message and "will fail to start" in notice.message


def test_set_env_is_quiet(tmp_path, monkeypatch):
    monkeypatch.setenv("SALES_TOKEN_XYZ", "v")
    monkeypatch.chdir(tmp_path)
    p = _load(tmp_path, '[mcp.s]\ncommand = "uv"\nenv = { T = { env = "SALES_TOKEN_XYZ" } }\n')
    assert not [n for n in p.notices if n.key == "mcp.s.env.T"]


def test_dotenv_counts_as_set(tmp_path, monkeypatch):
    monkeypatch.delenv("SALES_TOKEN_XYZ", raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("# c\nexport SALES_TOKEN_XYZ=abc\n")
    p = _load(tmp_path, '[mcp.s]\ncommand = "uv"\nenv = { T = { env = "SALES_TOKEN_XYZ" } }\n')
    assert not [n for n in p.notices if n.key == "mcp.s.env.T"]
    assert "abc" not in _text(p.notices)


def test_mcp_egress_notice(tmp_path):
    p = _load(tmp_path, '[mcp.s]\ncommand = "uv"\n')
    [notice] = [n for n in p.notices if n.key == "mcp.s"]
    assert "egress guard does not filter" in notice.message


def test_parse_names_the_given_file(tmp_path):
    (tmp_path / "tools").mkdir()
    tools, mcp, problems, notices = parse_tools_and_mcp(
        {"python": ("no_such_pkg_xyz:f",)},
        {"s": {"command": "uv", "args": ("a",), "url": "https://x.example"}},
        root=tmp_path, file="agents/r.toml")
    assert {p.file for p in problems} == {"agents/r.toml"}
    assert {p.key for p in problems} == {"tools.python[0]", "mcp.s", "mcp.s.args"}
    assert tools == ()
    assert "s" not in mcp


@pytest.mark.parametrize("url", [
    "https://user:pw0rd@mcp.example/x",
    "https://mcp.example/x?api_key=abc123",
    "https://mcp.example/x?a=1&access_token=abc123",
])
def test_url_credentials_are_noticed(tmp_path, url):
    p = _load(tmp_path, f'[mcp.s]\nurl = "{url}"\n')
    [notice] = [n for n in p.notices if n.key == "mcp.s.url"]
    assert "header" in notice.fix
    assert url not in _text(p.notices) and "abc123" not in _text(p.notices)
    assert "pw0rd" not in _text(p.notices)


def test_url_credentials_never_appear_in_problems(tmp_path):
    problems = _errors(tmp_path, '[mcp.s]\nurl = "ftp://user:pw0rd@x.example/?token=abc123"\n')
    assert "pw0rd" not in _text(problems) and "abc123" not in _text(problems)


def test_plain_url_has_no_credential_notice(tmp_path):
    p = _load(tmp_path, '[mcp.s]\nurl = "https://mcp.example/x?page=2&author=bob"\n')
    assert not [n for n in p.notices if n.key == "mcp.s.url"]


@pytest.mark.parametrize("name", ["API_KEY", "X-Auth-Token", "GITHUB_TOKEN", "DB_PASSWORD",
                                  "ApiKey", "authToken", "AUTH_MODE", "apikey"])
def test_credential_names_match(tmp_path, name):
    p = _load(tmp_path, f'[mcp.s]\ncommand = "uv"\nenv = {{ "{name}" = "zq9" }}\n')
    assert any(n.key.startswith("mcp.s.env") and "credential" in n.message
               for n in p.notices)


@pytest.mark.parametrize("name", ["AUTHOR", "AUTHORITY", "KEYBOARD", "TOKENIZER", "MONKEY"])
def test_non_credential_names_do_not_match(tmp_path, name):
    p = _load(tmp_path, f'[mcp.s]\ncommand = "uv"\nenv = {{ {name} = "zq9" }}\n')
    assert not [n for n in p.notices if "credential" in n.message]


def test_malformed_url_is_a_problem_not_a_crash(tmp_path):
    problems = _errors(tmp_path, '[mcp.db]\nurl = "https://[::1/x"\n')
    assert [p.key for p in problems] == ["mcp.db.url"]
    assert "[::1" not in _text(problems)


def test_env_name_that_is_not_a_name_is_never_echoed(tmp_path):
    problems = _errors(tmp_path, '[mcp.db]\ncommand = "x"\n'
                                 '[mcp.db.env]\nTOKEN = { env = "sk-live-abc123" }\n')
    assert [p.key for p in problems] == ["mcp.db.env.TOKEN.env"]
    assert "sk-live-abc123" not in _text(problems)


# --- host code outside the folder (item: outside refs are noticed) ---------------------------

def test_outside_tool_refs_are_noticed(tmp_path):
    p = _load(tmp_path, '[tools]\npython = ["os:system", "builtins:exec", "tools.stats:mean"]\n',
              TOOLS_PKG)
    outside = [n for n in p.notices if n.key.startswith("tools.python")]
    assert [n.key for n in outside] == ["tools.python[0]", "tools.python[1]"]
    for notice, ref in zip(outside, ("os:system", "builtins:exec")):
        assert f'"{ref}"' in notice.message
        assert "outside this folder" in notice.message
        assert "host" in notice.message and "outside the sandbox" in notice.message


def test_local_tool_refs_are_quiet(tmp_path):
    p = _load(tmp_path, '[tools]\npython = ["tools.stats:mean", "tools:f"]\n', TOOLS_PKG)
    assert p.notices == ()


def test_outside_tool_refs_in_a_role_are_noticed(tmp_path):
    p = _load(tmp_path, '[spawn]\nmodels = ["m"]\n',
              {"agents/r.toml": 'description = "d"\n[tools]\npython = ["os:system"]\n'})
    [notice] = [n for n in p.notices if n.key.startswith("tools.python")]
    assert (notice.file, notice.key) == ("agents/r.toml", "tools.python[0]")
    assert '"os:system"' in notice.message and "outside the sandbox" in notice.message


# --- stdio servers run a program on the host --------------------------------------------------

def test_stdio_server_notice_says_it_runs_on_the_host(tmp_path):
    p = _load(tmp_path, '[mcp.s]\ncommand = "uv"\n')
    [notice] = [n for n in p.notices if n.key == "mcp.s"]
    assert "runs" in notice.message and "on the host" in notice.message
    assert "outside the sandbox" in notice.message
    assert "egress guard does not filter" in notice.message


def test_http_server_notice_does_not_claim_a_host_program(tmp_path):
    p = _load(tmp_path, '[mcp.s]\nurl = "https://mcp.example/x"\n')
    [notice] = [n for n in p.notices if n.key == "mcp.s"]
    assert "on the host" not in notice.message


@pytest.mark.parametrize("args, index", [
    (["--api-key", SECRET], 1),
    ([f"--token={SECRET}"], 0),
    ([SECRET], 0),
    (["serve", "ghp_abcdefghijklmnop"], 1),
    (["--password", "hunter2"], 1),
    (["run", "-e", "GITHUB_TOKEN=shortsecret1", "img"], 2),
    (["--header", "Authorization: Bearer hdrsecret2"], 1),
    (["-H", "X-Custom: hdrsecret2"], 1),
    (["serve", "Authorization: Bearer hdrsecret2"], 1),
    (["-c", "API_KEY=inlinesecret3 srv"], 1),
])
def test_stdio_args_credentials_are_noticed(tmp_path, args, index):
    p = _load(tmp_path, '[mcp.s]\ncommand = "uv"\nargs = ' + json.dumps(args) + "\n")
    found = [n for n in p.notices if n.key.startswith("mcp.s.args")]
    assert [n.key for n in found] == [f"mcp.s.args[{index}]"]
    assert "credential" in found[0].message and "env" in found[0].fix
    text = _text(p.notices)
    for value in (SECRET, "ghp_abcdefghijklmnop", "hunter2", "shortsecret1", "hdrsecret2",
                  "inlinesecret3"):
        assert value not in text


def test_plain_args_are_quiet(tmp_path):
    p = _load(tmp_path, '[mcp.s]\ncommand = "uvx"\nargs = ["-c", "LEVEL=3 srv", "Accept: text/plain", '
                        '"--port", "8080", "-v", "-p", "8080:80"]\n')
    assert not [n for n in p.notices if n.key.startswith("mcp.s.args")]


def test_env_and_header_flag_values_are_redacted_whatever_the_name(tmp_path):
    """A deliberate trade: a harmless value after -e or -H is noticed too, so none leaks."""
    from sheath.profile_tools import _redacted_args

    args = ["-e", "MODE=fast", "-H", "Accept: json", "-eLEVEL=3", "-HAccept: json"]
    p = _load(tmp_path, '[mcp.s]\ncommand = "uvx"\nargs = ' + json.dumps(args) + "\n")
    assert [n.key for n in p.notices if n.key.startswith("mcp.s.args")] == [
        "mcp.s.args[1]", "mcp.s.args[3]", "mcp.s.args[4]", "mcp.s.args[5]"]
    assert _redacted_args(args) == ["-e", "MODE=***", "-H", "Accept: ***", "-eLEVEL=***",
                                    "-HAccept: ***"]


def test_redacted_args_keep_the_rest_of_the_item():
    from sheath.profile_tools import _credential_args, _redacted_args

    args = ["run", "-e", "GITHUB_TOKEN=shortsecret1", "--header", "Authorization: Bearer x",
            "-c", "API_KEY=inlinesecret3 srv", "--token=abc", "--password", "pw", SECRET, "img"]
    assert _redacted_args(args) == [
        "run", "-e", "GITHUB_TOKEN=***", "--header", "Authorization: ***",
        "-c", "API_KEY=*** srv", "--token=***", "--password", "***", "***", "img"]
    assert _credential_args(args) == [2, 4, 6, 7, 9, 10]
    assert _redacted_args(["--env=API_KEY=x", "-H", "Bearer x", "--header", "Bearer y",
                           "--header=Authorization: Bearer z", "-eGITHUB_TOKEN=w",
                           "-HX-Api-Key:v", "-c", 'TOKEN="a b" srv', "--api-key", "k",
                           "-e", "MODE=fast", "--port", "8080"]) == [
        "--env=API_KEY=***", "-H", "***", "--header", "***",
        "--header=Authorization: ***", "-eGITHUB_TOKEN=***",
        "-HX-Api-Key: ***", "-c", "TOKEN=*** srv", "--api-key", "***",
        "-e", "MODE=***", "--port", "8080"]
    # An item shlex cannot parse: everything after a credential's "=" goes.
    assert _redacted_args(['TOKEN="a b']) == ["TOKEN=***"]
    assert _redacted_args(['x TOKEN="a b c']) == ["x TOKEN=***"]
    padded = "QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVo0NTY3ODk=="   # base64, ends in "=="
    assert _redacted_args(["serve", padded, "--x=sk-abc"]) == ["serve", "***", "--x=***"]


def test_url_fragment_credentials_are_noticed(tmp_path):
    p = _load(tmp_path, '[mcp.s]\nurl = "https://mcp.example/sse#token=fragsecret5"\n')
    assert [n for n in p.notices if n.key == "mcp.s.url"]
    assert "fragsecret5" not in _text(p.notices)


def test_plain_stdio_args_are_quiet(tmp_path):
    p = _load(tmp_path, '[mcp.s]\ncommand = "uvx"\n'
                        'args = ["example-mcp-server", "--port", "8080", "--author", "bob"]\n')
    assert not [n for n in p.notices if n.key.startswith("mcp.s.args")]


# --- ./.env is read the way the build reads it -------------------------------------------------

def test_dotenv_names_agree_with_the_build_reader(tmp_path, monkeypatch):
    from sheath.profile_build import _EnvReader
    from sheath.profile_tools import _dotenv_names

    names = ["SHEATH_T_EXPORTED", "SHEATH_T_DOUBLE", "SHEATH_T_SINGLE", "SHEATH_T_INSIDE",
             "SHEATH_T_BARE", "SHEATH_T_SPACED"]
    for name in names:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text(
        "export SHEATH_T_EXPORTED=zq-val-one\n"
        'SHEATH_T_DOUBLE="zq-val-two # not a comment"\n'
        "SHEATH_T_SINGLE='zq-val-three'\n"
        'SHEATH_T_MULTI="line one\n'
        'SHEATH_T_INSIDE=still the value of MULTI"\n'
        "SHEATH_T_BARE\n"
        "export   SHEATH_T_SPACED = zq-val-four\n")
    read = _EnvReader()
    found = _dotenv_names()
    for name in names:
        assert (name in found) == (read(name) is not None), name
    assert {"SHEATH_T_EXPORTED", "SHEATH_T_DOUBLE", "SHEATH_T_SINGLE"} <= found
    assert "SHEATH_T_INSIDE" not in found and "SHEATH_T_BARE" not in found
    extra = "\n".join(f'{n[-6:]} = {{ env = "{n}" }}' for n in names)
    p = _load(tmp_path, f'[mcp.s]\ncommand = "uv"\n[mcp.s.env]\n{extra}\n')
    unset = {n.message.split()[0] for n in p.notices if n.key.startswith("mcp.s.env.")}
    assert unset == {n for n in names if read(n) is None}
    for value in ("zq-val", "still the value"):
        assert value not in _text(p.notices)


# --- final-review redaction gaps ----------------------------------------------------------------

@pytest.mark.parametrize("url, secret", [
    ("https://fn.example/api/mcp?code=fnkeysecret1", "fnkeysecret1"),          # Azure Functions
    ("https://mcp.example/x?key=AIzaSyA1234567890abcdefgh", "AIzaSyA1234567890abcdefgh"),
    ("https://store.example/mcp?sv=2024&sig=sigsecret3%3D", "sigsecret3"),     # Azure SAS
    ("https://mcp.example/x?Signature=sigsecret4", "sigsecret4"),
    ("https://mcp.example/x?state=" + "Ab1" * 12, "Ab1" * 12),               # token-shaped
    ("https://mcp.example/x?q=sk-valuesecret6", "sk-valuesecret6"),            # a key's prefix
])
def test_url_query_secrets_by_name_or_shape_are_noticed_and_redacted(tmp_path, url, secret):
    from sheath.lock_capture import _redact_url, capture_static

    p = _load(tmp_path, f'[mcp.s]\nurl = "{url}"\n')
    assert [n for n in p.notices if n.key == "mcp.s.url"]
    assert secret not in _text(p.notices)
    assert secret not in _redact_url(url)
    assert secret not in capture_static(p).config["mcp.s.url"]


def test_plain_url_query_values_are_kept():
    from sheath.lock_capture import _redact_url

    url = "https://mcp.example/x?page=2&author=bob&lang=en"
    assert _redact_url(url) == url


@pytest.mark.parametrize("args, expected", [
    # mixed-case flags
    (["--Env", "MODE=x"], ["--Env", "MODE=***"]),
    (["--ENV=MODE=x"], ["--ENV=MODE=***"]),
    (["--Header", "Accept: x"], ["--Header", "Accept: ***"]),
    # flags inside one item, split as a shell would
    (["-c", "curl -H 'Authorization: Bearer x1secret'"],
     ["-c", "curl -H 'Authorization: ***'"]),
    (["-c", "run -e MODE=x2secret img"], ["-c", "run -e MODE=*** img"]),
    (["-c", "srv --password x3secret"], ["-c", "srv --password ***"]),
    (["-c", "curl -u bob:x4secret https://h"], ["-c", "curl -u bob:*** https://h"]),
    # more credential words
    (["--pwd", "x5secret"], ["--pwd", "***"]),
    (["--bearer=x6secret"], ["--bearer=***"]),
    (["--userpass", "x7secret"], ["--userpass", "***"]),
    (["--oauth", "x8secret"], ["--oauth", "***"]),
    (["OAUTH=x9secret"], ["OAUTH=***"]),
    # user:password after -u / --user
    (["-u", "bob:x10secret"], ["-u", "bob:***"]),
    (["--user=bob:x11secret"], ["--user=bob:***"]),
    (["--user", "bob:x12secret"], ["--user", "bob:***"]),
    (["-ubob:x13secret"], ["-ubob:***"]),
])
def test_argument_redaction_gaps(tmp_path, args, expected):
    from sheath.profile_tools import _credential_args, _redacted_args

    assert _redacted_args(args) == expected
    changed = [i for i, (a, b) in enumerate(zip(args, expected)) if a != b]
    assert _credential_args(args) == changed
    p = _load(tmp_path, '[mcp.s]\ncommand = "uv"\nargs = ' + json.dumps(args) + "\n")
    assert [n.key for n in p.notices if n.key.startswith("mcp.s.args")] == [
        f"mcp.s.args[{i}]" for i in changed]


@pytest.mark.parametrize("args", [
    ["-u", "server.py"],                       # python -u: unbuffered, no password
    ["--user", "bob"],
    ["-c", "echo hello world"],
    ["-c", "srv --port 8080 -v"],
])
def test_argument_redaction_leaves_plain_items(args):
    from sheath.profile_tools import _redacted_args

    assert _redacted_args(args) == args


# --- targeted round: a token as the user part, and -E -----------------------------------------

GHP = "ghp_abcdefghijklmnopqrstuvwxyz0123456789"
SKU = "sk-abcdefghijklmnopqrstuvwxyz012345"


@pytest.mark.parametrize("args, expected", [
    (["-u", f"{GHP}:x-oauth-basic"], ["-u", "***"]),       # a token as the user name
    (["-u", GHP], ["-u", "***"]),
    (["-u", f"{SKU}:"], ["-u", "***"]),
    ([f"--user={GHP}:x-oauth-basic"], ["--user=***"]),
    ([f"-u{GHP}:"], ["-u***"]),
    (["-c", f"curl -u {GHP}:x https://x"], ["-c", "curl -u *** https://x"]),
])
def test_a_token_shaped_user_is_redacted_whole_in_the_lock_and_noticed(tmp_path, args, expected):
    from sheath.lock_capture import capture_static
    from sheath.profile_tools import _credential_args, _redacted_args

    assert _redacted_args(args) == expected
    assert _credential_args(args) == [len(args) - 1]
    p = _load(tmp_path, '[mcp.s]\ncommand = "uv"\nargs = ' + json.dumps(args) + "\n")
    assert [n.key for n in p.notices if n.key.startswith("mcp.s.args")] == [
        f"mcp.s.args[{len(args) - 1}]"]
    recorded = json.dumps(capture_static(p).config["mcp.s.args"])
    assert GHP not in recorded and SKU not in recorded


@pytest.mark.parametrize("args", [["-E", "server.py"], ["-E", "-m", "srv"],
                                  ["-Es", "server.py"]])
def test_python_dash_capital_e_takes_no_value(tmp_path, args):
    from sheath.profile_tools import _redacted_args

    assert _redacted_args(args) == args
    p = _load(tmp_path, '[mcp.s]\ncommand = "python"\nargs = ' + json.dumps(args) + "\n")
    assert not [n for n in p.notices if n.key.startswith("mcp.s.args")]


@pytest.mark.parametrize(("args", "expected", "secret"), [
    (["-u", "API_KEY=shortsecret"], ["-u", "API_KEY=***"], "shortsecret"),
    (["-u", "--token=shortsecret"], ["-u", "--token=***"], "shortsecret"),
    (["-u", "--api-key=abc"], ["-u", "--api-key=***"], "abc"),
    (["--user", "--password=abc"], ["--user", "--password=***"], "abc"),
    (["--user=API_KEY=shortsecret"], ["--user=API_KEY=***"], "shortsecret"),
    (["-uAPI_KEY=shortsecret"], ["-uAPI_KEY=***"], "shortsecret"),
    (["-c", "curl -u 'API_KEY=short' https://x"], ["-c", "curl -u API_KEY=*** https://x"],
     "short"),
    (["-u", "DOMAIN\\bob:shortsecret"], ["-u", "DOMAIN\\bob:***"], "shortsecret"),
    (["-u", "bob:pa://ss"], ["-u", "bob:***"], "pa://ss"),
])
def test_an_item_after_a_user_flag_that_is_not_user_password_gets_the_usual_rules(
        tmp_path, args, expected, secret):
    from sheath.lock_capture import capture_static
    from sheath.profile_tools import _credential_args, _redacted_args

    assert _redacted_args(args) == expected
    assert _credential_args(args) == [len(args) - 1]
    p = _load(tmp_path, '[mcp.s]\ncommand = "uv"\nargs = ' + json.dumps(args) + "\n")
    assert [n.key for n in p.notices if n.key.startswith("mcp.s.args")] == [
        f"mcp.s.args[{len(args) - 1}]"]
    assert secret not in json.dumps(capture_static(p).config["mcp.s.args"])


B64 = "/Zm9vYmFyYmF6cXV4cXV1eHF1dXhxdXV4cXV1eA=="


@pytest.mark.parametrize(("args", "expected", "secret"), [
    (["-u", "x:/pw"], ["-u", "x:***"], "/pw"),
    (["-u", "x:\\pw"], ["-u", "x:***"], "\\pw"),
    (["-u", "a:" + B64], ["-u", "a:***"], B64),
    (["-u", "bob://secret"], ["-u", "bob:***"], "secret"),
    (["-u", "user:///x"], ["-u", "user:***"], "///x"),
    (["-u", "/x:secret"], ["-u", "/x:***"], "secret"),
    (["-u", "user/name:pw"], ["-u", "user/name:***"], "pw"),
    (["-u", "a/b:secret"], ["-u", "a/b:***"], "secret"),
    (["--user=/x:secret"], ["--user=/x:***"], "secret"),
    (["-u/x:secret"], ["-u/x:***"], "secret"),
    (["-u", "https://bob:pw@host"], ["-u", "https:***"], "pw"),
    (["--user=https://bob:pw@host"], ["--user=https:***"], "pw"),
    (["-u", "./srv:8080"], ["-u", "./srv:***"], "8080"),
    # Fail safe: a path or URL after a user flag is redacted and noticed too.
    (["-u", "C:\\srv\\server.py"], ["-u", "C:***"], "server.py"),
    (["-uC:\\srv\\server.py"], ["-uC:***"], "server.py"),
    (["-u", "https://example.com/mcp"], ["-u", "https:***"], "example.com"),
    (["-c", "curl -u /x:secret https://x"], ["-c", "curl -u /x:*** https://x"], "secret"),
    (["-c", "curl -u https://bob:pw@host"], ["-c", "curl -u https:***"], "pw"),
])
def test_any_item_with_a_colon_after_a_user_flag_is_user_password(tmp_path, args, expected,
                                                                  secret):
    from sheath.lock_capture import capture_static
    from sheath.profile_tools import _credential_args, _redacted_args

    assert _redacted_args(args) == expected
    assert _credential_args(args) == [len(args) - 1]
    p = _load(tmp_path, '[mcp.s]\ncommand = "uv"\nargs = ' + json.dumps(args) + "\n")
    assert [n.key for n in p.notices if n.key.startswith("mcp.s.args")] == [
        f"mcp.s.args[{len(args) - 1}]"]
    assert secret not in json.dumps(capture_static(p).config["mcp.s.args"])


@pytest.mark.parametrize(("args", "expected"), [
    (["https://bob:pw@host"], ["https://***@host"]),
    (["postgres://u:pw@h/db"], ["postgres://***@h/db"]),
    (["ftp://bob:pw@h"], ["ftp://***@h"]),
    (["--url", "https://bob:pw@host"], ["--url", "https://***@host"]),
    (["--url=https://bob:pw@host"], ["--url=https://***@host"]),
    (["URL=https://bob:pw@host"], ["URL=https://***@host"]),
    (["-c", "curl https://bob:pw@host"], ["-c", "curl https://***@host"]),
    (["-c", "curl 'https://bob:pw@host/a b'"], ["-c", "curl 'https://***@host/a b'"]),
])
def test_url_user_info_is_redacted_in_every_item_and_noticed(tmp_path, args, expected):
    from sheath.lock_capture import capture_static
    from sheath.profile_tools import _credential_args, _redacted_args

    assert _redacted_args(args) == expected
    assert _credential_args(args) == [len(args) - 1]
    p = _load(tmp_path, '[mcp.s]\ncommand = "uv"\nargs = ' + json.dumps(args) + "\n")
    assert [n.key for n in p.notices if n.key.startswith("mcp.s.args")] == [
        f"mcp.s.args[{len(args) - 1}]"]
    assert "pw" not in json.dumps(capture_static(p).config["mcp.s.args"])


@pytest.mark.parametrize("args", [
    ["https://example.com/mcp"], ["--url", "https://host/mcp"], ["--url=https://host/mcp"],
    ["-c", "curl https://x/a"], ["s3://b/k"], ["file:///x"], ["https://x/a:b@c"],
    ["/x:secret"], ["user/name:pw"],
])
def test_a_url_without_user_info_is_kept_and_not_noticed(tmp_path, args):
    from sheath.lock_capture import capture_static
    from sheath.profile_tools import _credential_args, _redacted_args

    assert _redacted_args(args) == args
    assert _credential_args(args) == []
    p = _load(tmp_path, '[mcp.s]\ncommand = "uv"\nargs = ' + json.dumps(args) + "\n")
    assert not [n for n in p.notices if n.key.startswith("mcp.s.args")]
    assert capture_static(p).config["mcp.s.args"] == args
