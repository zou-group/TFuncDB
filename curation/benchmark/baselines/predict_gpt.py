"""Arm C — a general-purpose GPT agent on the same staged inputs as arm B.

Two backends, selected by `cfg["arms"]["gpt"]["backend"]`:

* ``codex``      — the real Codex CLI product. On this cluster's CentOS 7 kernel Codex cannot
                   create the user namespace its sandbox needs, and the only workaround flag
                   (`--dangerously-bypass-approvals-and-sandbox`) is blocked by policy, so this
                   backend degrades to `error="codex_sandbox_unavailable"` rather than crashing.
* ``responses``  — a matched-scaffold agent: a real tool-use loop on the OpenAI Responses API
                   whose tool surface (bash / read_file / write_file / edit_file / glob / grep)
                   is deliberately the same one arm B's settings expose. Holding the scaffold
                   fixed makes `claude - gpt` a model contrast rather than a product-UX contrast.

Blinding is identical to arm B: inputs arrive only through `common.stage_inputs`, every tool
path is containment-checked against the workspace and rejected if it names anything in
`common.FORBIDDEN`, every tool call is written to the transcript, and `common.audit_run`
discards a run that references either repo, the example studies or the ground truth.

The scaffold itself — `Sandbox` (path confinement + the six tool implementations), `TOOL_SPECS`
(the provider-neutral registry), `execute_tool` (dispatch, error surfacing and truncation) and
`_truncate` — is deliberately provider-agnostic and is imported unchanged by
`predict_claude_matched.py` (arm D). Arms C and D therefore run *the same code*, not two
implementations of the same description, which is what makes `gpt - claude_matched` a model
contrast. Anything below that is provider-specific lives in `_run_responses`.
"""

from __future__ import annotations

import fnmatch
import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent                  # benchmark/baselines
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "scoring"))        # common, the shared scorer modules

import common as C                                    # noqa: E402
# The two generalist arms MUST return the identical dict; sharing the constructor is how that
# is guaranteed rather than asserted.
from predict_claude import control_dir, count_rows, report   # noqa: E402,F401

EXP = HERE                                              # prompts live beside this file
CODEX = shutil.which("codex") or "codex"
CODEX_HOME = os.environ.get("CODEX_HOME", str(Path.home() / ".codex"))

# ======================================================================================
# PRICE TABLE — USD per 1,000,000 tokens.
# !!! PLACEHOLDER CONSTANT !!!  These are NOT verified list prices. `usd` from the
# `responses` backend is therefore an estimate; correct this table before any dollar figure
# is reported. Token counts in the returned `usage` block are exact and unaffected.
# ======================================================================================
PRICES: dict[str, dict[str, float]] = {
    "gpt-5.5":       {"input": 1.25, "cached_input": 0.125, "output": 10.00},
    "gpt-5":         {"input": 1.25, "cached_input": 0.125, "output": 10.00},
    "gpt-5.3-codex": {"input": 1.25, "cached_input": 0.125, "output": 10.00},
}
DEFAULT_PRICE = {"input": 1.25, "cached_input": 0.125, "output": 10.00}

#: CURATOR_NO_CACHE=1 forces every request to pay full input price. On this API that means a
#: unique `prompt_cache_key` per request (there is no opt-out flag) AND resending the history
#: rather than referencing it with `previous_response_id`.
NO_CACHE = os.environ.get("CURATOR_NO_CACHE") == "1"

MAX_TOOL_OUTPUT = 30_000        # chars returned to the model from any one tool call
DEFAULT_BASH_TIMEOUT = 120      # seconds
MAX_BASH_TIMEOUT = 600
DEFAULT_MAX_STEPS = 60          # model turns before the loop is cut off


# --------------------------------------------------------------------------------------
# workspace
# --------------------------------------------------------------------------------------
def _setup_workspace(study: str, k: int, cfg: dict, arm: str = "gpt") -> Path:
    """Blinded workspace for one cell. `arm` names the sub-tree so a second arm on this same
    scaffold (arm D) stages identically without a second copy of this function."""
    ws = C.BLIND / arm / study / f"k{k}"
    if ws.exists():
        shutil.rmtree(ws)
    ws.mkdir(parents=True)
    C.stage_inputs(study, cfg, ws)
    return ws


def _render_prompt(study: str, cfg: dict, ws: Path) -> str:
    # CURATOR_GENERALIST_PROMPT names an alternative prompt file in this directory. Unset, the
    # frozen prompt is used, so the arm definition is unchanged for every existing run.
    _pf = os.environ.get("CURATOR_GENERALIST_PROMPT", "prompt_generalist.md")
    prompt = (EXP / _pf).read_text() \
        .replace("{STUDY_DOI}", str(cfg["studies"][study]["doi"])) \
        .replace("{WORKSPACE}", str(ws))
    (ws / "prompt.txt").write_text(prompt)
    return prompt


#: Public aliases for the two staging helpers, so a second arm on this scaffold imports them
#: by name rather than reaching for an underscore. Same objects, no behaviour of their own.
setup_workspace = _setup_workspace
render_prompt = _render_prompt


def _truncate(s: str, n: int = MAX_TOOL_OUTPUT) -> str:
    s = s if isinstance(s, str) else str(s)
    return s if len(s) <= n else s[:n] + f"\n... [truncated, {len(s) - n} more chars]"


# ======================================================================================
# backend: responses  — matched-scaffold tool loop
# ======================================================================================
class ToolError(Exception):
    """A tool refused the call. Surfaced to the model as text, never raised out of the loop."""


class Sandbox:
    """The workspace-confined tool implementations handed to the model.

    Every path goes through `_resolve`, which (a) rejects anything naming a token in
    `common.FORBIDDEN` once the workspace's own path is masked out, and (b) requires the
    resolved path to be inside the workspace. Symlinks are resolved before the containment
    check, so a symlink planted in `sources/` cannot be used to walk out.
    """

    def __init__(self, ws: Path):
        self.ws = Path(ws).resolve()
        self._spellings = sorted({str(Path(ws)), str(self.ws)}, key=len, reverse=True)

    # -- guards ------------------------------------------------------------------------
    def _mask(self, s: str) -> str:
        for f in self._spellings:
            s = s.replace(f, "")
        return s

    def _forbidden(self, s: str) -> str | None:
        probe = self._mask(str(s))
        for tok in C.FORBIDDEN:
            if tok in probe:
                return tok
        return None

    def _resolve(self, path) -> Path:
        raw = str(path or "").strip()
        if not raw:
            raise ToolError("path is required")
        tok = self._forbidden(raw)
        if tok is not None:
            raise ToolError(f"refused: path references '{tok}', which is outside this task")
        p = Path(raw)
        p = (p if p.is_absolute() else self.ws / p).resolve()
        if p != self.ws and self.ws not in p.parents:
            raise ToolError(f"refused: {raw} resolves outside the workspace")
        return p

    def rel(self, p: Path) -> str:
        try:
            return str(Path(p).resolve().relative_to(self.ws))
        except ValueError:
            return str(p)

    # -- tools -------------------------------------------------------------------------
    def bash(self, command: str = "", timeout_s: int | None = None, **_) -> str:
        if not str(command).strip():
            raise ToolError("command is required")
        tok = self._forbidden(command)
        if tok is not None:
            raise ToolError(f"refused: command references '{tok}', which is outside this task")
        t = int(timeout_s or DEFAULT_BASH_TIMEOUT)
        t = max(1, min(t, MAX_BASH_TIMEOUT))
        try:
            proc = subprocess.run(["bash", "-c", command], cwd=str(self.ws), text=True,
                                  capture_output=True, timeout=t, env=C.clean_env())
            out = (proc.stdout or "") + (("\n[stderr]\n" + proc.stderr) if proc.stderr else "")
            return _truncate(f"[exit {proc.returncode}]\n{out}")
        except subprocess.TimeoutExpired as te:
            got = te.stdout.decode(errors="replace") if isinstance(te.stdout, bytes) else (te.stdout or "")
            return _truncate(f"[TIMEOUT after {t}s]\n{got}")

    def read_file(self, path: str = "", offset: int = 0, limit: int = 2000, **_) -> str:
        p = self._resolve(path)
        if not p.exists():
            raise ToolError(f"no such file: {self.rel(p)}")
        if p.is_dir():
            raise ToolError(f"{self.rel(p)} is a directory; use glob or bash `ls`")
        try:
            text = p.read_text(errors="strict")
        except (UnicodeDecodeError, ValueError):
            raise ToolError(
                f"{self.rel(p)} is not a text file ({p.stat().st_size} bytes). Open it with "
                "bash + python (pandas/openpyxl) instead.") from None
        lines = text.splitlines()
        off = max(0, int(offset or 0))
        lim = max(1, int(limit or 2000))
        chunk = lines[off:off + lim]
        body = "\n".join(f"{off + i + 1}\t{ln}" for i, ln in enumerate(chunk))
        if off + lim < len(lines):
            body += f"\n... [{len(lines) - off - lim} more lines]"
        return _truncate(body) or "[empty file]"

    def write_file(self, path: str = "", content: str = "", **_) -> str:
        p = self._resolve(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content if content is not None else "")
        return f"wrote {self.rel(p)} ({len(content or '')} chars)"

    def edit_file(self, path: str = "", old: str = "", new: str = "", **_) -> str:
        p = self._resolve(path)
        if not p.exists():
            raise ToolError(f"no such file: {self.rel(p)}")
        text = p.read_text(errors="replace")
        n = text.count(old or "")
        if not old:
            raise ToolError("`old` is required")
        if n == 0:
            raise ToolError("`old` not found in the file")
        if n > 1:
            raise ToolError(f"`old` occurs {n} times; make it unique")
        p.write_text(text.replace(old, new or "", 1))
        return f"edited {self.rel(p)}"

    def glob(self, pattern: str = "**/*", **_) -> str:
        pat = str(pattern or "**/*").strip()
        if self._forbidden(pat):
            raise ToolError("refused: pattern references content outside this task")
        if pat.startswith("/"):
            pat = pat.lstrip("/")
        hits = []
        for p in sorted(self.ws.glob(pat)):
            if p.is_file():
                hits.append(self.rel(p))
            if len(hits) >= 500:
                break
        return "\n".join(hits) if hits else f"[no match for {pattern}]"

    def grep(self, pattern: str = "", path: str = ".", **_) -> str:
        if not pattern:
            raise ToolError("pattern is required")
        root = self._resolve(path or ".")
        try:
            rx = re.compile(pattern)
        except re.error as exc:
            raise ToolError(f"bad regex: {exc}") from None
        files = [root] if root.is_file() else [p for p in sorted(root.rglob("*")) if p.is_file()]
        hits = []
        for f in files:
            if fnmatch.fnmatch(f.name, "*.xlsx") or fnmatch.fnmatch(f.name, "*.pdf"):
                continue
            try:
                for i, line in enumerate(f.read_text(errors="replace").splitlines(), 1):
                    if rx.search(line):
                        hits.append(f"{self.rel(f)}:{i}: {line[:300]}")
                        if len(hits) >= 300:
                            return _truncate("\n".join(hits) + "\n... [more matches suppressed]")
            except (OSError, ValueError):
                continue
        return "\n".join(hits) if hits else f"[no match for {pattern}]"


#: The tool registry, in the ONE provider-neutral form both matched-scaffold arms read from.
#: Names, descriptions and JSON schemas are the comparison's controlled variable: editing this
#: list changes arms C and D together, which is the only way they can stay matched.
TOOL_SPECS = [
    {"name": "bash",
     "description": "Run a shell command with the workspace as the working directory. "
                    "Returns exit code, stdout and stderr, truncated. Use it for python, "
                    "pandas/openpyxl, ls, head, unzip and anything else.",
     "parameters": {"type": "object", "properties": {
         "command": {"type": "string", "description": "the shell command"},
         "timeout_s": {"type": "integer", "description": "seconds, default 120, max 600"}},
         "required": ["command"]}},
    {"name": "read_file",
     "description": "Read a UTF-8 text file in the workspace, with line numbers.",
     "parameters": {"type": "object", "properties": {
         "path": {"type": "string", "description": "path relative to the workspace"},
         "offset": {"type": "integer", "description": "first line to return, 0-based"},
         "limit": {"type": "integer", "description": "how many lines, default 2000"}},
         "required": ["path"]}},
    {"name": "write_file",
     "description": "Write a file in the workspace, creating parent directories. Overwrites.",
     "parameters": {"type": "object", "properties": {
         "path": {"type": "string"}, "content": {"type": "string"}},
         "required": ["path", "content"]}},
    {"name": "edit_file",
     "description": "Replace one unique occurrence of `old` with `new` in a workspace file.",
     "parameters": {"type": "object", "properties": {
         "path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}},
         "required": ["path", "old", "new"]}},
    {"name": "glob",
     "description": "List workspace files matching a glob pattern, e.g. 'sources/**/*.xlsx'.",
     "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}},
                    "required": ["pattern"]}},
    {"name": "grep",
     "description": "Regex-search text files under a workspace path. Returns file:line: match.",
     "parameters": {"type": "object", "properties": {
         "pattern": {"type": "string"}, "path": {"type": "string", "description": "default '.'"}},
         "required": ["pattern"]}},
]

#: `delegate` is added only when CURATOR_DELEGATE=1, so the no-delegation baseline is
#: byte-identical to what it was before this option existed.
from delegate import DELEGATE_SPEC, DELEGATE_ON          # noqa: E402
if DELEGATE_ON:
    TOOL_SPECS = TOOL_SPECS + [DELEGATE_SPEC]

#: OpenAI Responses wire format. Derived, never hand-maintained.
TOOLS = [{"type": "function", **spec} for spec in TOOL_SPECS]

#: The dispatch allowlist. A model that hallucinates a tool name gets an error string, not a
#: `getattr` onto some other Sandbox attribute.
TOOL_NAMES = {spec["name"] for spec in TOOL_SPECS}


def anthropic_tools() -> list[dict]:
    """The same registry in Anthropic Messages wire format (`input_schema`, no `type`)."""
    return [{"name": s["name"], "description": s["description"],
             "input_schema": s["parameters"]} for s in TOOL_SPECS]


def execute_tool(box: "Sandbox", name: str, args: dict) -> str:
    """Run one tool call in `box` and return exactly what the model should see.

    Every failure mode becomes a string beginning `ERROR:` rather than an exception, so a bad
    call costs the agent one step instead of ending the run, and the output is truncated to
    `MAX_TOOL_OUTPUT` here — not at the call site — so both arms truncate identically.
    """
    fn = getattr(box, name, None)
    if fn is None or name not in TOOL_NAMES:
        out = f"ERROR: no such tool '{name}'"
    else:
        try:
            out = fn(**args)
        except ToolError as te:
            out = f"ERROR: {te}"
        except TypeError as te:
            out = f"ERROR: bad arguments: {te}"
        except Exception as exc:                                  # noqa: BLE001
            out = f"ERROR: {type(exc).__name__}: {exc}"
    return _truncate(out)


def _usd(model: str, usage_total: dict) -> float:
    p = PRICES.get(model, DEFAULT_PRICE)
    cached = usage_total.get("cached_input_tokens", 0)
    fresh = max(0, usage_total.get("input_tokens", 0) - cached)
    return round((fresh * p["input"] + cached * p["cached_input"]
                  + usage_total.get("output_tokens", 0) * p["output"]) / 1e6, 6)


def _dump(obj):
    if hasattr(obj, "model_dump"):
        return obj.model_dump(exclude_none=True)
    return obj


def _run_responses(study: str, k: int, cfg: dict, ws: Path, prompt: str, *,
                   model: str, cap: int, max_steps: int, trace: bool) -> tuple[list, dict]:
    """The tool-use loop. Returns (events, meta)."""
    from openai import OpenAI

    client = OpenAI()
    box = Sandbox(ws)
    events: list = []
    usage_total = {"input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0,
                   "reasoning_tokens": 0}
    meta = {"steps": 0, "error": None, "result_text": "", "usage": usage_total,
            "reasoning_effort": "high"}

    pending_input: list = [{"role": "user", "content": prompt}]
    #: Only needed under NO_CACHE, where the prefix cannot be referenced server-side.
    full_history: list = []
    prev_id: str | None = None
    delegate_fn = None
    if DELEGATE_ON:
        from delegate import make_openai_delegate
        delegate_fn = make_openai_delegate(client, model, box, events, usage_total,
                                           no_cache=NO_CACHE)
    use_reasoning = True
    t0 = time.time()

    for step in range(1, int(max_steps) + 1):
        if time.time() - t0 > cap:
            meta["error"] = "timeout"
            break
        kwargs = {"model": model, "tools": TOOLS, "input": pending_input}
        if NO_CACHE:
            # Measured: a UNIQUE prompt_cache_key per request drives cached_tokens to 0
            # (verified 2026-10-14: 5,888 -> 0 on a repeated 6k-token prefix). OpenAI has no
            # documented cache opt-out, and `previous_response_id` would carry the prefix
            # server-side, so the history is resent in full instead.
            kwargs["prompt_cache_key"] = f"nocache-{uuid.uuid4().hex}"
            kwargs["input"] = full_history + pending_input
        elif prev_id:
            kwargs["previous_response_id"] = prev_id
        if use_reasoning:
            kwargs["reasoning"] = {"effort": "high"}
        try:
            resp = client.responses.create(**kwargs)
        except Exception as exc:                                          # noqa: BLE001
            msg = f"{type(exc).__name__}: {exc}"
            if use_reasoning and ("reasoning" in msg or "effort" in msg):
                # degrade gracefully: this model does not take reasoning.effort=high
                use_reasoning = False
                meta["reasoning_effort"] = None
                events.append({"type": "notice", "step": step,
                               "text": "reasoning.effort rejected; retrying without it"})
                try:
                    kwargs.pop("reasoning", None)
                    resp = client.responses.create(**kwargs)
                except Exception as exc2:                                 # noqa: BLE001
                    meta["error"] = f"api_error: {type(exc2).__name__}: {exc2}"[:400]
                    break
            else:
                meta["error"] = f"api_error: {msg}"[:400]
                break

        meta["steps"] = step
        prev_id = resp.id
        u = _dump(getattr(resp, "usage", None)) or {}
        usage_total["input_tokens"] += int(u.get("input_tokens") or 0)
        usage_total["output_tokens"] += int(u.get("output_tokens") or 0)
        usage_total["cached_input_tokens"] += int(
            (u.get("input_tokens_details") or {}).get("cached_tokens") or 0)
        usage_total["reasoning_tokens"] += int(
            (u.get("output_tokens_details") or {}).get("reasoning_tokens") or 0)

        calls, texts = [], []
        for item in resp.output:
            t = getattr(item, "type", None)
            if t == "function_call":
                calls.append(item)
            elif t == "message":
                for blk in getattr(item, "content", []) or []:
                    if getattr(blk, "type", None) == "output_text":
                        texts.append(getattr(blk, "text", "") or "")
        if texts:
            events.append({"type": "assistant", "step": step, "text": "\n".join(texts)})
            meta["result_text"] = "\n".join(texts)

        if not calls:
            break

        if NO_CACHE:
            # EVERY output item is carried forward, not just function_call/message. A reasoning
            # model rejects a replayed `function_call` whose `reasoning` item is missing
            # ("provided without its required 'reasoning' item"), so filtering the history is
            # what broke the first attempt at this.
            full_history = full_history + pending_input + [_dump(i) for i in resp.output]

        pending_input = []
        for call in calls:
            name = call.name
            try:
                args = json.loads(call.arguments or "{}")
            except ValueError:
                args = {}
            events.append({"type": "tool_use", "step": step, "name": name, "input": args})
            if name == "delegate" and delegate_fn is not None:
                out = _truncate(delegate_fn(args, step))
            else:
                out = execute_tool(box, name, args)
            events.append({"type": "tool_result", "step": step, "name": name, "output": out})
            pending_input.append({"type": "function_call_output",
                                  "call_id": call.call_id, "output": out})
    else:
        meta["error"] = "step_cap_reached"

    if trace:
        tools = Counter(e["name"] for e in events if e.get("type") == "tool_use")
        print(f"    [gpt/responses {study} k{k}] {meta['steps']} steps, tools={dict(tools)}, "
              f"tokens={usage_total}", file=sys.stderr)
    return events, meta


# ======================================================================================
# backend: codex  — the real CLI
# ======================================================================================
_SANDBOX_RX = re.compile(
    r"namespace|landlock|seccomp|unshare|CLONE_NEWUSER|sandbox (?:setup|init|error|denied)"
    r"|failed to (?:create|initialize) sandbox|Operation not permitted", re.I)


def _run_codex(study: str, k: int, ws: Path, prompt: str, *,
               model: str, cap: int, trace: bool) -> tuple[list, dict]:
    env = C.clean_env()
    env["CODEX_HOME"] = CODEX_HOME
    cmd = [CODEX, "exec", "--json", "-m", model, "-C", str(ws), "--skip-git-repo-check",
           "--ephemeral", "--ignore-user-config", "-s", "workspace-write", prompt]
    # Control files live outside the workspace so the agent cannot read them back into the
    # transcript — see `control_dir` in predict_claude.py.
    control_dir("gpt", study, k).joinpath("cmd.json").write_text(
        json.dumps(cmd[:-1] + ["<prompt>"], indent=2))

    meta = {"steps": None, "error": None, "result_text": "",
            "usage": {"input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0}}
    stdout = stderr = ""
    try:
        proc = subprocess.run(cmd, cwd=str(ws), capture_output=True, text=True,
                              timeout=cap, env=env, stdin=subprocess.DEVNULL)
        stdout, stderr = proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as te:
        meta["error"] = "timeout"
        stdout = te.stdout.decode(errors="replace") if isinstance(te.stdout, bytes) else (te.stdout or "")
        stderr = te.stderr.decode(errors="replace") if isinstance(te.stderr, bytes) else (te.stderr or "")
    except FileNotFoundError as exc:
        return [], meta | {"error": f"codex_cli_missing: {exc}"}

    events: list = []
    for line in stdout.splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                events.append(json.loads(line))
            except ValueError:
                pass
    if stderr:
        (ws / "stderr.log").write_text(stderr[-40000:])
        events.append({"type": "stderr", "text": stderr[-8000:]})

    # Usage: Codex reports token counts in a few event shapes across versions; take the last
    # dict anywhere in the stream that carries input/output token fields.
    def _walk(o):
        if isinstance(o, dict):
            if "input_tokens" in o or "total_tokens" in o:
                yield o
            for v in o.values():
                yield from _walk(v)
        elif isinstance(o, list):
            for v in o:
                yield from _walk(v)

    for ev in events:
        for u in _walk(ev):
            meta["usage"]["input_tokens"] = int(u.get("input_tokens") or meta["usage"]["input_tokens"])
            meta["usage"]["output_tokens"] = int(u.get("output_tokens") or meta["usage"]["output_tokens"])
            meta["usage"]["cached_input_tokens"] = int(
                u.get("cached_input_tokens") or (u.get("input_tokens_details") or {}).get("cached_tokens")
                or meta["usage"]["cached_input_tokens"])
    # Final answer = the last `agent_message` item; anything else (e.g. the stderr event) is
    # not the model speaking.
    for ev in reversed(events):
        item = ev.get("item") if isinstance(ev, dict) else None
        if isinstance(item, dict) and item.get("type") == "agent_message":
            meta["result_text"] = str(item.get("text") or "")[:500]
            break
    meta["steps"] = sum(1 for e in events
                        if isinstance(e, dict) and e.get("type") == "item.completed"
                        and isinstance(e.get("item"), dict)
                        and e["item"].get("type") == "command_execution")

    blob = stdout + "\n" + stderr
    produced = any((ws / "out" / f).exists() for f in ("screens.csv", "effects.csv", "notes.json"))
    if not produced and _SANDBOX_RX.search(blob):
        # KNOWN on this CentOS 7 kernel: Codex cannot create the user namespace its sandbox
        # needs. The only workaround is --dangerously-bypass-approvals-and-sandbox, which is
        # blocked by policy and is deliberately NOT added here.
        meta["error"] = "codex_sandbox_unavailable"
    elif not events and not meta["error"]:
        meta["error"] = "no_events"

    if trace:
        print(f"    [gpt/codex {study} k{k}] {len(events)} events, err={meta['error']}",
              file=sys.stderr)
    return events, meta


# ======================================================================================
# arm C
# ======================================================================================
def predict_gpt(study: str, k: int, cfg: dict, *, trace: bool = True,
                max_steps: int | None = None) -> dict:
    arm = cfg["arms"]["gpt"]
    backend = str(arm.get("backend", "responses")).strip().lower()
    cap = int(arm.get("wall_s_cap", 3600))
    model = str(arm.get("codex_model") or arm.get("model")) if backend == "codex" \
        else str(arm.get("model", "gpt-5.5"))

    ws = _setup_workspace(study, k, cfg)
    prompt = _render_prompt(study, cfg, ws)

    t0 = time.time()
    if backend == "codex":
        events, meta = _run_codex(study, k, ws, prompt, model=model, cap=cap, trace=trace)
    elif backend == "responses":
        events, meta = _run_responses(study, k, cfg, ws, prompt, model=model, cap=cap,
                                      max_steps=int(max_steps or DEFAULT_MAX_STEPS),
                                      trace=trace)
    else:
        return report("gpt", study, k, model, ws, audit="not_run", leak_hits=[], usd=None,
                      wall_s=0.0, turns=None, error=f"unknown_backend: {backend}",
                      result_text="")
    wall = round(time.time() - t0, 1)

    (ws / "transcript.jsonl").write_text("\n".join(json.dumps(e, default=str) for e in events))
    (ws / "meta.json").write_text(json.dumps(meta, indent=2, default=str))

    usd = _usd(model, meta.get("usage") or {}) if (meta.get("usage") or {}).get("output_tokens") \
        else None
    clean, hits = C.audit_run(events, ws)
    if not clean:                              # blinding violated -> discard, do not score
        return report("gpt", study, k, model, ws, audit="FAIL_leak", leak_hits=hits[:6],
                      usd=usd, wall_s=wall, turns=meta.get("steps"),
                      error="audit_failed_leak", result_text=str(meta.get("result_text", ""))[:500])

    rep = report("gpt", study, k, model, ws, audit="pass", leak_hits=[], usd=usd, wall_s=wall,
                 turns=meta.get("steps"), error=meta.get("error"),
                 result_text=str(meta.get("result_text", ""))[:500])
    if rep["error"] is None and not (rep["screens_csv_exists"] and rep["effects_csv_exists"]):
        rep["error"] = "incomplete_output"
    return rep


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Arm C: general-purpose GPT agent.")
    ap.add_argument("--study", required=True)
    ap.add_argument("--k", type=int, default=0)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--max-steps", type=int, default=None,
                    help="override the responses-backend step cap (smoke tests)")
    args = ap.parse_args()
    cfg = C.load_config()
    rep = predict_gpt(args.study, args.k, cfg, max_steps=args.max_steps)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rep, indent=2, default=str))
    print(f"[gpt] {args.study} k{args.k}: audit={rep['audit']} "
          f"screens={rep['n_screens']} effects={rep['n_effect_rows']} "
          f"${rep['usd']} {rep['wall_s']}s turns={rep['turns']} err={rep['error']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
