"""JSON Schema (draft 2020-12) for ``sheath.toml`` and ``agents/<name>.toml``, generated from
the key table the loader checks (``PROFILE_DOCUMENT``, ``ROLE_DOCUMENT``).

The schema is for editors and CI: validate the parsed TOML against it. It is a subset of what
the loader enforces. It checks keys, types, enums, patterns, required keys and non-empty
arrays, but not numeric bounds, rules between keys (provider combinations, ``spawn.models``
holding ``default_model``), file existence, path confinement, or whether a ``module:attr``
reference imports. A document the schema accepts can still be refused by ``load_profile``; one
the schema rejects is always refused. ``jsonschema`` is not a dependency of sheath: the schema
is plain data.
"""

from __future__ import annotations

import typing
from collections.abc import Mapping
from typing import Any, Literal

from .profile_roles import ROLE_DOCUMENT
from .profile_tables import NO_DEFAULT, Choice, Key, MapOf, Table, _strip_optional
from .profile_tests import CASE_DOCUMENT, CHECK_KEY, CHECK_TABLE
from .profiles import PROFILE_DOCUMENT

DIALECT = "https://json-schema.org/draft/2020-12/schema"

_SUBSET_NOTE = (
    "This schema is a subset of what sheath checks when it loads a profile: it covers keys, "
    "types, enums, patterns, required keys and non-empty arrays, but not numeric bounds, rules "
    "between keys (such as provider combinations), file existence, path confinement, or whether "
    "a module:attr reference imports. A document that passes can still be refused by sheath; "
    "one that fails always is.")

# Descriptions for keys derived from the config dataclasses, as "Class.field".
_FIELD_DOCS: Mapping[str, str] = {
    "ModelSpec.name": "The model name.",
    "ModelSpec.provider": "How the chat client is built: openai, azure_openai, or factory "
                          "(your own client_factory).",
    "ModelSpec.base_url": "An OpenAI-compatible endpoint; needs api_key.",
    "ModelSpec.azure_endpoint": "The Azure OpenAI endpoint, with provider = azure_openai.",
    "ModelSpec.api_version": "The Azure OpenAI API version, with provider = azure_openai.",
    "ModelSpec.client_factory": 'A "module:attr" chat-client factory, with provider = factory.',
    "ModelSpec.store": "Whether the provider stores responses.",
    "Behaviors.plan": "Let the agent write a plan before it acts.",
    "Behaviors.todos": "Give the agent a todo list tool.",
    "Behaviors.verify": "Have the agent check its work before it finishes.",
    "SheathConfig.spill_threshold_bytes": "Tool returns larger than this become handles.",
    "SheathConfig.max_spill_bytes": "A tool return larger than this is rejected, not stored; "
                                    "saved script output is cut to it.",
    "SheathConfig.max_context_window_tokens": "The model's context window, in tokens.",
    "SheathConfig.max_output_tokens": "Tokens reserved for the model's output.",
    "SheathConfig.keep_last_tool_call_groups": "Compaction keeps this many of the newest "
                                               "tool-call groups intact.",
    "SheathConfig.tool_loop_max_iterations": "Model round-trips allowed per turn; omit for the "
                                             "client's own setting.",
    "SheathConfig.tool_loop_max_consecutive_errors": "Tool errors in a row that end a turn; "
                                                     "omit for the client's own setting.",
    "SheathConfig.subagent_max_concurrent": "Sub-agent tasks that may run at once.",
    "SheathConfig.subagent_task_timeout_s": "Bound, in seconds, on one sub-agent task's "
                                            "working time, from when it gets a slot; a role "
                                            "may set its own timeout_s.",
    "SheathConfig.max_emit_bytes": "Largest emit payload from the sandbox.",
    "SheathConfig.max_control_bytes": "Largest new-handles file read from the sandbox.",
    "SheathConfig.max_new_handles": "Most handle records adopted from one run.",
    "SheathConfig.max_publish_bytes": "Largest file publish_file will deliver.",
    "SheathConfig.max_input_bytes": "Largest upload add_input will accept.",
    "SheathConfig.max_input_tree_files": "Most files add_input_tree will stage.",
    "SheathConfig.max_input_tree_bytes": "Most bytes add_input_tree will stage.",
    "SheathConfig.idle_ttl_s": "Seconds an idle conversation lives before it expires; omit "
                               "for never.",
    "SheathConfig.keep_conversation_workspaces": "Keep a conversation's workspace on disk "
                                                 "after it closes or expires.",
    "SandboxConfig.timeout_s": "Seconds one run_python call may take.",
    "SandboxConfig.max_memory_mb": "Memory limit for run_python, in MB.",
    "SandboxConfig.max_file_size_mb": "Largest file the code may write, in MB (local backend "
                                      "only).",
    "SandboxConfig.backend": "container (isolated) or local (not a security boundary).",
    "SandboxConfig.container_runtime": "podman or docker; omit to auto-detect.",
    "SandboxConfig.network": "Whether sandboxed code has network access.",
    "SandboxConfig.pip_packages": "Packages installed into the sandbox's package layer.",
    "SandboxConfig.max_cpus": "CPU limit for the container.",
    "SandboxConfig.preinstalled": "Packages the sandbox image already has.",
    "SandboxConfig.require_isolation": "Refuse to run without a real isolation boundary.",
    "SandboxConfig.build_on_demand": "Build a missing sandbox image on first use; omit to "
                                     "build unless isolation is required.",
    "SandboxConfig.build_timeout_s": "Seconds allowed to build the image and package layer.",
    "SandboxConfig.max_output_bytes": "Bytes shown per output stream (head and tail); a longer "
                                      "stream is saved as a handle.",
    "FetchConfig.max_bytes": "Largest response fetch_url will read.",
    "FetchConfig.timeout_s": "Seconds to wait on one request.",
    "FetchConfig.allowed_schemes": "URL schemes fetch_url may use.",
    "FetchConfig.allow_private_hosts": "Hostnames or CIDRs exempted from the internal-address "
                                       "denylist.",
    "FetchConfig.max_redirects": "Redirect hops followed.",
    "FetchConfig.total_timeout_s": "Wall-clock bound, in seconds, on one fetch.",
    "FetchConfig.max_bytes_ceiling": "Hard cap on a per-call max_bytes the model supplies.",
    "FetchConfig.trusted_hosts": "Exact hostnames whose content is labelled trusted "
                                 "when fetched over https, on every port and path.",
    "ScreenConfig.enabled": "Turn the content screen on.",
    "ScreenConfig.on_flag": "A flagged result: annotate (the model gets it with a notice) or "
                            "withhold.",
    "ScreenConfig.on_error": "A result that could not be checked: withhold, or pass (the model "
                             "gets it with a notice).",
    "ScreenConfig.scan_whole_bytes": "Largest text, in bytes, scanned whole when it arrives; a "
                                     "larger one is scanned as the model reads it.",
    "ScreenConfig.timeout_s": "Seconds for each 8 KiB of text scanned at once, or for each text "
                              "if that gives more.",
    "ScreenConfig.trust_inputs": "Whether uploads and input folders are trusted unless the host "
                                 "says otherwise.",
    "SearchConfig.provider": "The search provider.",
    "SearchConfig.max_results": "Results returned per search.",
    "SearchConfig.timeout_s": "Seconds to wait on a search.",
    "DocumentConfig.ocr": "Run OCR on scanned or image documents.",
    "SpawnPolicy.models": "Models a spawned sub-agent may use (an allowlist).",
    "SpawnPolicy.default_model": "The model used when the agent names none; omit for the "
                                 "first of models.",
    "SpawnPolicy.max_subagents": "Sub-agents spawned per conversation, at every depth.",
    "SpawnPolicy.max_depth": "Deepest nesting of sub-agents.",
    "SpawnPolicy.max_messages": "send_message calls per conversation.",
    "SpawnPolicy.max_message_chars": "Characters allowed per message.",
}

_SCALARS: dict[Any, str] = {str: "string", int: "integer", float: "number", bool: "boolean"}


def _anchored(pattern: str) -> str:
    return f"^(?:{pattern})$"   # the loader matches in full; JSON Schema patterns search


def _annotation(tp: Any, key: Key | None = None) -> dict[str, Any]:
    tp = _strip_optional(tp)
    origin = typing.get_origin(tp)
    if origin is Literal:
        values = list(typing.get_args(tp))
        return {"type": "string" if isinstance(values[0], str) else "integer", "enum": values}
    if origin is tuple:
        out: dict[str, Any] = {"type": "array",
                               "items": _annotation(typing.get_args(tp)[0])}
        if key is not None:
            if key.pattern is not None:
                out["items"]["pattern"] = _anchored(key.pattern)
            if key.nonempty:
                out["minItems"] = 1
        return out
    out = {"type": _SCALARS[tp]}
    if key is not None and key.pattern is not None:
        out["pattern"] = _anchored(key.pattern)
    return out


def _form(form: Any, key: Key | None = None) -> dict[str, Any]:
    if isinstance(form, Table):
        return _table(form)
    if isinstance(form, MapOf):
        out: dict[str, Any] = {"type": "object", "additionalProperties": False}
        value = _describe(_form(form.value.type, form.value), form.value.doc)
        pattern = _anchored(form.name_pattern) if form.name_pattern is not None else "^.*$"
        out["patternProperties"] = {pattern: value}
        return out
    if isinstance(form, Choice):
        options = [_form(f) for f in form.forms]
        return options[0] if len(options) == 1 else {"anyOf": options}
    return _annotation(form, key)


def _describe(schema: dict[str, Any], text: str) -> dict[str, Any]:
    if text:
        schema["description"] = text
    return schema


def _table(table: Table) -> dict[str, Any]:
    properties: dict[str, Any] = {}
    for name, key in table.keys.items():
        doc = key.doc
        if not doc and table.target is not None:
            doc = _FIELD_DOCS.get(f"{table.target.__name__}.{name}", "")
        sub = _form(key.type, key)
        if not doc and isinstance(key.type, (Table, MapOf)):
            doc = getattr(key.type, "doc", "")
        if key.default is not NO_DEFAULT and key.default is not None:
            default = key.default
            sub["default"] = list(default) if isinstance(default, tuple) else default
        properties[name] = _describe(sub, doc)
    out: dict[str, Any] = {"type": "object", "properties": properties,
                           "additionalProperties": False}
    required = [n for n, k in table.keys.items() if k.required]
    if required:
        out["required"] = required
    return _describe(out, table.doc)


def _document(root: Table, title: str, what: str) -> dict[str, Any]:
    schema = {"$schema": DIALECT, "title": title, **_table(root)}
    schema["description"] = f"{what} {_SUBSET_NOTE}"
    return schema


def profile_schema() -> dict[str, Any]:
    """The JSON Schema of ``sheath.toml``, generated from ``PROFILE_DOCUMENT``.

    It is a subset of what ``load_profile`` enforces: it has no numeric minimum or maximum, no
    rule that spans keys (provider combinations, ``spawn.default_model`` in ``spawn.models``),
    no file or path checks (confinement to the folder, existence), and no import checks. A
    document it rejects is always refused by the loader; one it accepts may still be."""
    return _document(PROFILE_DOCUMENT, "sheath profile", PROFILE_DOCUMENT.doc)


def role_schema() -> dict[str, Any]:
    """The JSON Schema of ``agents/<name>.toml``, generated from ``ROLE_DOCUMENT``. It is a
    subset of what the loader enforces, as ``profile_schema`` is."""
    return _document(ROLE_DOCUMENT, "sheath sub-agent role",
                     f"{ROLE_DOCUMENT.doc} The role's name is the file name.")


def case_schema() -> dict[str, Any]:
    """The JSON Schema of ``tests/<name>.toml``, generated from ``CASE_DOCUMENT`` and
    ``CHECK_TABLE``. Each ``[[check]]`` table must hold exactly one key. It is a subset of what
    the loader enforces, as ``profile_schema`` is: no positive-``timeout_s`` rule, no regular
    expression, path confinement or file existence checks."""
    schema = _document(CASE_DOCUMENT, "sheath test case", CASE_DOCUMENT.doc)
    check = _table(CHECK_TABLE)
    check.update(minProperties=1, maxProperties=1)
    schema["properties"][CHECK_KEY] = {
        "type": "array", "minItems": 1, "items": check,
        "description": "The checks on the run; each table sets exactly one check key."}
    schema.setdefault("required", []).append(CHECK_KEY)
    return schema
