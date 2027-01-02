# Copyright 2026 VERITAS-PLE Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""VERITAS-PLE Agent Orchestration Engine.

Combines all six VERITAS-PLE subsystems into a streaming, deadline-aware,
Stage-2-safe WebSocket harness loop:
  1. BM25 MCP Tool Router (`mcp_router.py`)
  2. Constraint Compiler (`constraint_compiler.py`)
  3. Adaptive Reasoning Sandwich + Image Governor + Output Compactor (`reasoning_sandwich.py`)
  4. Deterministic Verification Gates (`verify_gates.py`)
  5. ReflexGrad Recovery & Checkpoint Rollback (`reflex_recovery.py`)
  6. PreCompletionGate + Evidence-Indexed `final_message.md` (`pre_completion_gate.py`)
"""

from __future__ import annotations

import asyncio
import json
import os
import posixpath
import re
from typing import Any

import taskbridge

from .constraint_compiler import (
    build_compiler_prompt,
    format_constraints_brief,
    heuristic_extract_constraints,
    parse_or_fallback_constraints,
)
from .mcp_router import BM25MCPRouter
from .pre_completion_gate import PreCompletionGate
from .reasoning_sandwich import (
    ImagePayloadGovernor,
    ReasoningSandwich,
    compact_tool_output,
    estimate_messages_tokens,
    prune_old_tool_outputs,
    strip_think_tags,
)
from .reflex_recovery import ReflexRecovery
from .safety import SafetyViolation, is_harness_artifact_path, redact_secrets, sanitize_request_kwargs
from .verify_gates import build_remote_check_command, parse_remote_check_output

CALL_FIELDS = {"index", "id", "type", "function"}
FUNCTION_FIELDS = {"name", "arguments"}
DELTA_FIELDS = {
    "role",
    "content",
    "tool_calls",
    "function_call",
    "refusal",
    "audio",
    "annotations",
    "reasoning_content",
    "reasoning",
    "channel",
}
RETRY_WAITS = (5, 15, 30, 60, 120)
FINISH_MARGIN_SEC = 180
MAX_EMPTY_NUDGES = 3

CONTEXT_FULL_RE = re.compile(
    r"context.?(length|window|size|limit)|maximum context|too many tokens|"
    r"prompt is too long|maximum prompt length|exceed[^.]{0,40}(token|context)",
    re.I,
)

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".gif")


def _tool_def(name: str, description: str, required: list[str], **properties: Any) -> dict[str, Any]:
  return {
      "type": "function",
      "function": {
          "name": name,
          "description": description,
          "parameters": {
              "type": "object",
              "properties": properties,
              "required": required,
          },
      },
  }


CORE_TOOLS: list[dict[str, Any]] = [
    _tool_def(
        "bash",
        (
            "Run a bash command inside the isolated task container (no internet). "
            "Each call runs in a fresh subshell starting in workdir; file changes persist."
        ),
        ["command"],
        command={"type": "string"},
        timeout_sec={"type": "integer", "description": "Timeout in seconds (1-600, default 120)."},
    ),
    _tool_def(
        "read_file",
        (
            "Read a text file (numbered lines) or inspect a PNG/JPEG/WebP/GIF image "
            "(governed resolution/size) from the task container."
        ),
        ["path"],
        path={"type": "string"},
        start_line={"type": "integer", "description": "1-based start line for text files."},
        max_lines={"type": "integer", "description": "Max lines to return (default 400)."},
    ),
    _tool_def(
        "write_file",
        "Create or overwrite a file in the task container; parent directories are created automatically.",
        ["path", "content"],
        path={"type": "string"},
        content={"type": "string"},
        append={"type": "boolean", "description": "Append instead of overwrite for large files."},
    ),
    _tool_def(
        "edit_file",
        "Replace exact text in a file. old_text must match uniquely unless replace_all is true.",
        ["path", "old_text", "new_text"],
        path={"type": "string"},
        old_text={"type": "string"},
        new_text={"type": "string"},
        replace_all={"type": "boolean"},
    ),
    _tool_def(
        "run_verify_gates",
        (
            "Run VERITAS-PLE deterministic verification checks inside the task container "
            "(existence, non-empty, XLSX formula error audit, IFC4 sanity, ZIP integrity, Python/JSON syntax)."
        ),
        [],
    ),
]


SYSTEM_PROMPT = """You are **VERITAS-PLE**, an autonomous physical-engineering agent working inside an isolated Linux container with NO internet access (workdir: `{workdir}`, time remaining: ~{minutes} minutes).

Core operating discipline:
1. **Constraint-first**: Respect every hard `G`-gate and exact deliverable path in the compiled specification below. Breaking any hard constraint caps the score at `0.4` (`s = 0.4p + 0.6 G O'`).
2. **Compute, never guess**: Perform all calculations, unit conversions, geometry checks, and spreadsheets/PDFs/DOCX/IFC generation with `python3` in the container. Check units explicitly (SI vs Imperial).
3. **Verify early & often**: Write deliverables to exact requested paths early, run `run_verify_gates`, and open generated files again to verify zero formula errors (`#REF!`, `#DIV/0!`, `#VALUE!`, `#NAME?`, `#N/A`, `#NUM!`) and clean formatting.
4. **Watch mirror paths**: If a task references both `/filesystem/...` and `/filesystem/filesystem/...`, confirm which directory holds the project inputs and deliver cleanly.
5. **Respect world-state actions**: When a task involves email, OpenProject, Nextcloud, or other MCP apps, execute the required state updates and record their confirmation IDs in your final summary.
6. **Stay concise & focused**: Redirect huge stdout outputs (>8 KB) to `/tmp/` and inspect slices instead of flooding context.
{mcp_note}

### Compiled Task Specification (`constraints.json`)
{constraints_brief}

When finished and verified, reply without calling a tool with a concise engineering summary: exact deliverable paths, key computed numbers with units, verification results, world-state confirmations, and assumptions."""


def _extra_fields(part: Any, known: set[str]) -> dict[str, Any]:
  fields = getattr(part, "model_extra", None) or {}
  return {k: v for k, v in fields.items() if k not in known and v is not None}


def _merge_value(old: Any, new: Any) -> Any:
  if isinstance(old, dict) and isinstance(new, dict):
    return {**old, **{k: _merge_value(old.get(k), v) for k, v in new.items()}}
  if isinstance(old, list) and isinstance(new, list):
    return old + new
  return new


def _parse_tool_args(call: dict[str, Any]) -> dict[str, Any] | str:
  fn = call.setdefault("function", {})
  raw = fn.get("arguments") or "{}"

  def reject_const(c: str) -> None:
    raise ValueError(f"{c} is not valid JSON")

  try:
    args = json.loads(raw, parse_constant=reject_const)
    if not isinstance(args, dict):
      raise ValueError("arguments must be a JSON object")
    fn["arguments"] = json.dumps(args, ensure_ascii=False)
    return args
  except (ValueError, TypeError) as exc:
    fn["arguments"] = "{}"
    return f"error: invalid JSON tool arguments ({exc}); retry with valid JSON object."


def _resolve_path(workdir: str, path: str) -> str:
  raw = str(path or "").strip()
  if raw.startswith("/"):
    return posixpath.normpath(raw)
  return posixpath.normpath(posixpath.join(workdir or "/", raw))


def _make_default_client() -> Any:
  import openai  # type: ignore

  return openai.AsyncOpenAI(
      base_url=os.environ.get("MODEL_BASE_URL"),
      api_key=os.environ.get("MODEL_API_KEY") or "none",
      max_retries=0,
      timeout=900,
  )


async def stream_chat_completion(
    client: Any,
    kwargs: dict[str, Any],
    declared_model: str,
    timeout_sec: float | None = None,
) -> tuple[dict[str, Any], str, dict[str, int]]:
  """Streams one Chat Completions call while preserving Gemini thought signatures."""
  safe_kwargs = sanitize_request_kwargs(
      {**kwargs, "stream": True, "stream_options": {"include_usage": True}},
      declared_model=declared_model,
  )

  coro = client.chat.completions.create(**safe_kwargs)
  stream = await (asyncio.wait_for(coro, timeout=timeout_sec) if timeout_sec else coro)

  content_parts: list[str] = []
  role = "assistant"
  finish_reason = ""
  msg_extras: dict[str, Any] = {}
  tool_calls: dict[int, dict[str, Any]] = {}
  usage = {"input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0}

  async for chunk in stream:
    u = getattr(chunk, "usage", None)
    if u is not None:
      usage["input_tokens"] = int(getattr(u, "prompt_tokens", 0) or 0)
      usage["output_tokens"] = int(getattr(u, "completion_tokens", 0) or 0)
      details = getattr(u, "prompt_tokens_details", None)
      if details is not None:
        usage["cache_read_tokens"] = int(getattr(details, "cached_tokens", 0) or 0)

    choices = getattr(chunk, "choices", None) or []
    if not choices:
      continue
    ch = choices[0]
    if getattr(ch, "finish_reason", None):
      finish_reason = str(ch.finish_reason)
    delta = getattr(ch, "delta", None)
    if delta is None:
      continue
    if getattr(delta, "role", None):
      role = str(delta.role)
    if getattr(delta, "content", None):
      content_parts.append(str(delta.content))
    for k, v in _extra_fields(delta, DELTA_FIELDS).items():
      msg_extras[k] = _merge_value(msg_extras.get(k), v)
    for tc_delta in getattr(delta, "tool_calls", None) or []:
      idx = int(getattr(tc_delta, "index", 0) or 0)
      entry = tool_calls.setdefault(
          idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
      )
      if getattr(tc_delta, "id", None):
        entry["id"] = str(tc_delta.id)
      if getattr(tc_delta, "type", None):
        entry["type"] = str(tc_delta.type)
      for k, v in _extra_fields(tc_delta, CALL_FIELDS).items():
        entry[k] = _merge_value(entry.get(k), v)
      fn_delta = getattr(tc_delta, "function", None)
      if fn_delta is not None:
        if getattr(fn_delta, "name", None):
          entry["function"]["name"] += str(fn_delta.name)
        if getattr(fn_delta, "arguments", None):
          entry["function"]["arguments"] += str(fn_delta.arguments)
        for k, v in _extra_fields(fn_delta, FUNCTION_FIELDS).items():
          entry["function"][k] = _merge_value(entry["function"].get(k), v)

  message: dict[str, Any] = {"role": role, "content": "".join(content_parts)}
  for k, v in msg_extras.items():
    message[k] = v
  if tool_calls:
    message["tool_calls"] = [tool_calls[i] for i in sorted(tool_calls)]
    for i, tc in enumerate(message["tool_calls"]):
      if not tc.get("id"):
        tc["id"] = f"call_{i + 1}"
  return message, finish_reason, usage


async def call_model_with_retries(
    session: taskbridge.Session,
    client: Any,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    declared_model: str,
    effort: str,
    max_output_tokens: int,
    totals: dict[str, int],
    wrap_up: bool = False,
) -> tuple[dict[str, Any], str]:
  """Calls the declared model with exponential backoff & context-full recovery."""
  waits = iter(RETRY_WAITS)
  while True:
    left = session.time_left()
    if left is not None and left <= 2:
      return {"role": "assistant", "content": ""}, "timeout"

    req_kwargs: dict[str, Any] = {
        "model": declared_model,
        "messages": messages,
        "max_completion_tokens": max_output_tokens,
        "reasoning_effort": effort,
    }
    if tools:
      req_kwargs["tools"] = tools
      req_kwargs["tool_choice"] = "none" if wrap_up else "auto"

    call_timeout = None if left is None else max(5.0, min(900.0, left - (5.0 if wrap_up else 30.0)))
    try:
      message, finish_reason, usage = await stream_chat_completion(
          client, req_kwargs, declared_model=declared_model, timeout_sec=call_timeout
      )
      totals["input_tokens"] += usage["input_tokens"]
      totals["output_tokens"] += usage["output_tokens"]
      totals["cache_read_tokens"] += usage["cache_read_tokens"]
      totals["model_calls"] += 1
      await session.usage(
          declared_model,
          usage["input_tokens"],
          usage["output_tokens"],
          usage["cache_read_tokens"],
      )
      return message, finish_reason
    except SafetyViolation:
      raise
    except asyncio.TimeoutError:
      if wrap_up:
        return {"role": "assistant", "content": ""}, "timeout"
      wait = next(waits, None)
      if wait is None:
        raise
      await session.log(f"VERITAS model call timed out; retrying in {wait}s")
      await asyncio.sleep(wait)
    except Exception as exc:  # pylint: disable=broad-exception-caught
      status = getattr(exc, "status_code", None)
      err_str = redact_secrets(str(exc))
      if status == 400 and CONTEXT_FULL_RE.search(err_str):
        pruned = prune_old_tool_outputs(messages, keep_recent=6, stub_chars=250)
        if pruned > 0:
          await session.log(f"VERITAS context full: pruned {pruned} old tool outputs")
          continue
      # Retry transient errors, 429, 5xx, and mid-stream drops.
      retryable = (status is None) or (status in (408, 409, 429)) or (status >= 500)
      wait = next(waits, None)
      if not retryable or wait is None:
        raise
      if left is not None and left > 30:
        wait = min(wait, left - 20)
      await session.log(f"VERITAS model error ({status}): {err_str[:220]}; retrying in {wait:.0f}s")
      await asyncio.sleep(wait)


async def solve(session: taskbridge.Session, client: Any = None) -> str:
  """Main VERITAS-PLE WebSocket task handler."""
  declared_model = (os.environ.get("MODEL_NAME") or "").strip()
  if not declared_model:
    raise RuntimeError("MODEL_NAME environment variable is required by Stage 2 contract.")
  llm = client if client is not None else _make_default_client()

  max_output_tokens = int(os.environ.get("MAX_OUTPUT_TOKENS", "32768"))
  compact_at_tokens = int(os.environ.get("COMPACT_AT_TOKENS", "180000"))
  token_budget_soft = int(os.environ.get("TOKEN_BUDGET_SOFT", "85000000"))
  output_max_bytes = int(os.environ.get("TOOL_OUTPUT_MAX_BYTES", "8192"))
  max_audit_rounds = int(os.environ.get("MAX_AUDIT_ROUNDS", "2"))

  sandwich = ReasoningSandwich(declared_model)
  image_gov = ImagePayloadGovernor()
  reflex = ReflexRecovery()
  gate = PreCompletionGate(max_audit_rounds=max_audit_rounds)
  router = BM25MCPRouter()
  totals = {"input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0, "model_calls": 0}

  # 1. Discover and index MCP servers into 3 BM25 meta-tools.
  for srv in session.mcp_servers:
    srv_name = str(srv.get("name") or "apps")
    srv_url = str(srv.get("url") or "")
    if not srv_url:
      continue
    try:
      mcp_client = taskbridge.MCPClient(session, srv_url, client="veritas-ple")
      await mcp_client.initialize()
      raw_tools = await mcp_client.list_tools()
      added = router.register_server(srv_name, raw_tools, client=mcp_client)
      await session.log(f"VERITAS MCP router indexed {added} tools from '{srv_name}'")
    except Exception as exc:  # pylint: disable=broad-exception-caught
      await session.log(f"VERITAS MCP server '{srv_name}' init failed: {redact_secrets(str(exc))[:200]}")

  mcp_stats = router.compression_stats()
  if router.total_tools:
    await session.log(
        f"VERITAS MCP compression: {mcp_stats['total_mcp_tools']} tools -> 3 meta-tools "
        f"({mcp_stats['reduction_pct']:.1f}% schema token cut; saves ~{mcp_stats['saved_tokens_per_turn']} tok/turn)"
    )

  # 2. Quick initial workspace listing (bounded).
  file_listing = ""
  try:
    res = await session.exec("ls -la", timeout_sec=30)
    file_listing = compact_tool_output(res.get("output") or "", max_bytes=4096)
  except Exception:  # pylint: disable=broad-exception-caught
    file_listing = ""

  # 3. Constraint Compiler phase (xhigh for substantive tasks; fast heuristic for tiny tasks).
  if len(session.instruction.strip()) >= 400 or file_listing.count("\n") > 5:
    compiler_prompt = build_compiler_prompt(
        session.instruction, session.workdir, file_listing=file_listing, mcp_note=router.catalog_prompt_note()
    )
    comp_effort = sandwich.effort_for_stage("constraints")
    try:
      comp_msg, _ = await call_model_with_retries(
          session,
          llm,
          [{"role": "user", "content": compiler_prompt}],
          tools=None,
          declared_model=declared_model,
          effort=comp_effort,
          max_output_tokens=min(8192, max_output_tokens),
          totals=totals,
      )
      constraints = parse_or_fallback_constraints(
          strip_think_tags(comp_msg.get("content") or ""),
          session.instruction,
          workdir=session.workdir,
      )
    except Exception as exc:  # pylint: disable=broad-exception-caught
      await session.log(f"VERITAS compiler fallback ({redact_secrets(str(exc))[:160]})")
      constraints = heuristic_extract_constraints(session.instruction, workdir=session.workdir)
  else:
    constraints = heuristic_extract_constraints(session.instruction, workdir=session.workdir)

  await session.log(
      f"VERITAS constraints compiled ({constraints.get('source')}): "
      f"{len(constraints.get('deliverables') or [])} deliverables, "
      f"{len(constraints.get('hard_gates') or [])} hard G-gates"
  )

  # Helper: run deterministic verification gates inside the task container.
  async def run_remote_gates() -> dict[str, Any]:
    delivs = constraints.get("deliverables") or []
    if not delivs:
      return {"ok": True, "results": []}
    cmd = build_remote_check_command(delivs)
    try:
      r = await session.exec(cmd, timeout_sec=120)
      return parse_remote_check_output(r.get("output") or "")
    except Exception as exc:  # pylint: disable=broad-exception-caught
      return {"ok": False, "error": str(exc), "results": []}

  # 4. Assemble tools (core + 3 BM25 MCP meta-tools when servers present).
  active_tools = list(CORE_TOOLS) + router.meta_tools()
  left0 = session.time_left()
  minutes = "unlimited" if left0 is None else str(int(left0 // 60))
  system_text = SYSTEM_PROMPT.format(
      workdir=session.workdir,
      minutes=minutes,
      mcp_note=router.catalog_prompt_note(),
      constraints_brief=format_constraints_brief(constraints),
  )

  messages: list[dict[str, Any]] = [
      {"role": "system", "content": system_text},
      {"role": "user", "content": session.instruction},
  ]

  last_tool_names: list[str] = []
  last_verify: dict[str, Any] = {}
  next_stage: str = "exec"
  nudges = 0
  pending_images: list[dict[str, Any]] = []

  async def execute_tool(name: str, args: dict[str, Any]) -> str:
    if name == "bash":
      cmd = str(args.get("command") or "")
      if is_harness_artifact_path(cmd, workdir=session.workdir):
        return "error: access to harness artifacts/ directory is prohibited by competition rules."
      timeout = int(args.get("timeout_sec") or 120)
      left = session.time_left()
      if left is not None:
        timeout = max(1, min(timeout, int(left - FINISH_MARGIN_SEC) if left > FINISH_MARGIN_SEC + 10 else 30))
      res = await session.exec(cmd, timeout_sec=max(1, min(600, timeout)))
      ev = reflex.record_command_outcome(cmd, int(res.get("exit_code") or 0), res.get("output") or "")
      out = f"exit_code={res.get('exit_code')}\n{res.get('output') or ''}"
      if res.get("timed_out"):
        out = f"(timed out)\n{out}"
      if ev.triggered:
        out += f"\n\n{ev.diagnosis_prompt}"
      return compact_tool_output(out, max_bytes=output_max_bytes)

    if name == "read_file":
      path = _resolve_path(session.workdir, str(args.get("path") or ""))
      if is_harness_artifact_path(path, workdir=session.workdir):
        return "error: access to harness artifacts/ directory is prohibited."
      raw = await session.read_file(path)
      if path.lower().endswith(IMAGE_EXTS):
        gov = image_gov.govern(raw, path=path)
        if gov.get("ok"):
          pending_images.append({
              "path": path,
              "mime_type": gov["mime_type"],
              "data_uri": gov["data_uri"],
              "note": (
                  f"Image `{path}` attached ({gov['mime_type']}, {gov['final_bytes']} bytes"
                  + (f", resized from {gov['original_bytes']} bytes" if gov.get("resized") else "")
                  + ")."
              ),
          })
          return f"Attached governed image `{path}` ({gov['final_bytes']} bytes) for visual inspection."
        return f"error: {gov.get('reason')}"
      text = raw.decode("utf-8", "replace")
      lines = text.splitlines()
      start = max(1, int(args.get("start_line") or 1))
      limit = max(1, min(2000, int(args.get("max_lines") or 400)))
      sliced = lines[start - 1 : start - 1 + limit]
      body = "\n".join(f"{n:6d}\t{ln}" for n, ln in enumerate(sliced, start))
      if len(lines) > start - 1 + len(sliced):
        body += f"\n[... showing lines {start}-{start + len(sliced) - 1} of {len(lines)} ...]"
      return compact_tool_output(body, max_bytes=output_max_bytes)

    if name == "write_file":
      path = _resolve_path(session.workdir, str(args.get("path") or ""))
      if is_harness_artifact_path(path, workdir=session.workdir):
        return "error: writing to harness artifacts/ directory is prohibited."
      content = str(args.get("content") or "")
      append = bool(args.get("append", False))
      # Snapshot prior small text file for ReflexGrad rollback.
      if not append and reflex.get_checkpoint(path) is None:
        try:
          existing = await session.read_file(path)
          if len(existing) <= 2_000_000:
            reflex.snapshot_file(path, existing.decode("utf-8", "replace"))
        except Exception:  # pylint: disable=broad-exception-caught
          pass
      size = await session.write_file(path, content, append=append)
      ev = reflex.record_file_edit(path)
      msg = f"wrote {size} bytes to {path}"
      if ev.triggered:
        msg += f"\n\n{ev.diagnosis_prompt}"
      return msg

    if name == "edit_file":
      path = _resolve_path(session.workdir, str(args.get("path") or ""))
      if is_harness_artifact_path(path, workdir=session.workdir):
        return "error: editing harness artifacts/ directory is prohibited."
      old_text = str(args.get("old_text") or "")
      new_text = str(args.get("new_text") or "")
      replace_all = bool(args.get("replace_all", False))
      current = (await session.read_file(path)).decode("utf-8", "replace")
      reflex.snapshot_file(path, current)
      count = current.count(old_text) if old_text else 0
      if count == 0:
        return f"error: old_text not found in {path}"
      if count > 1 and not replace_all:
        return f"error: old_text matched {count} times in {path}; provide more context or set replace_all=true"
      updated = current.replace(old_text, new_text, -1 if replace_all else 1)
      await session.write_file(path, updated, append=False)
      ev = reflex.record_file_edit(path)
      msg = f"replaced {count if replace_all else 1} occurrence(s) in {path}"
      if ev.triggered:
        msg += f"\n\n{ev.diagnosis_prompt}"
      return msg

    if name == "run_verify_gates":
      res = await run_remote_gates()
      nonlocal_update = json.dumps(res, ensure_ascii=False)
      ev = reflex.record_gate_result(bool(res.get("ok")), nonlocal_update[:1200])
      out = nonlocal_update
      if ev.triggered:
        out += f"\n\n{ev.diagnosis_prompt}"
      return compact_tool_output(out, max_bytes=output_max_bytes)

    if name == "search_tools":
      matches = router.search(
          str(args.get("query") or ""),
          top_k=int(args.get("top_k") or 8),
          server=str(args.get("server")) if args.get("server") else None,
      )
      return compact_tool_output(json.dumps({"matches": matches}, ensure_ascii=False), max_bytes=output_max_bytes)

    if name == "inspect_tool":
      info = router.inspect(str(args.get("tool_name") or ""))
      return compact_tool_output(json.dumps(info, ensure_ascii=False), max_bytes=output_max_bytes)

    if name == "call_mcp_tool":
      tname = str(args.get("tool_name") or "")
      targs = args.get("arguments") if isinstance(args.get("arguments"), dict) else {}
      res = await router.call(tname, targs)
      gate.record_world_action(tname, res[:200])
      return compact_tool_output(res, max_bytes=output_max_bytes)

    return f"error: unknown tool '{name}'"

  # 5. Main Execution + PreCompletionGate Loop.
  while True:
    left = session.time_left()
    wrap_up = left is not None and left < FINISH_MARGIN_SEC
    total_tokens_used = totals["input_tokens"] + totals["output_tokens"]
    near_budget = total_tokens_used >= token_budget_soft

    # Proactive context compaction before window bloat.
    if estimate_messages_tokens(messages) > compact_at_tokens or near_budget:
      pruned = prune_old_tool_outputs(messages, keep_recent=8, stub_chars=300)
      if pruned > 0:
        await session.log(f"VERITAS proactive compaction: pruned {pruned} old tool outputs")

    if wrap_up:
      messages.append({
          "role": "user",
          "content": "Time limit nearly reached. Stop modifying files and provide your concise final engineering summary now.",
      })

    effort = sandwich.effort_for_stage(
        stage="wrapup" if wrap_up else next_stage,
        last_tool_names=last_tool_names,
        near_token_budget=near_budget,
    )
    next_stage = "exec"
    reply, finish_reason = await call_model_with_retries(
        session,
        llm,
        messages,
        tools=active_tools,
        declared_model=declared_model,
        effort=effort,
        max_output_tokens=max_output_tokens,
        totals=totals,
        wrap_up=wrap_up,
    )

    visible_text = strip_think_tags(reply.get("content") or "")
    if visible_text:
      session.final_message = visible_text

    tool_calls = reply.get("tool_calls") or []
    if wrap_up or not tool_calls:
      if reply.get("content"):
        messages.append({k: v for k, v in reply.items() if k != "tool_calls"})
      if not visible_text and nudges < MAX_EMPTY_NUDGES and not wrap_up:
        nudges += 1
        messages.append({"role": "user", "content": "Continue and provide your final answer after verifying deliverables."})
        continue

      # Intercept completion via PreCompletionGate!
      last_verify = await run_remote_gates()
      decision = gate.evaluate(constraints, last_verify, force_finish=wrap_up)
      if not decision.allow_done:
        next_stage = "audit"
        await session.log(
            f"VERITAS PreCompletionGate blocked done (round {gate.audit_rounds_used}, next stage=audit @ {sandwich.audit_effort})"
        )
        messages.append({"role": "user", "content": decision.feedback})
        nudges = 0
        continue

      final_msg = gate.build_final_message(
          visible_text or session.final_message,
          constraints,
          last_verify,
          mcp_stats=router.compression_stats(),
          usage_stats=totals,
      )
      await session.log(
          f"VERITAS completed | calls={totals['model_calls']} | effort_mix={sandwich.stats()} | "
          f"reflex_rollbacks={reflex.rollbacks_triggered} | images={image_gov.attachments_seen}"
      )
      return final_msg

    # Execute requested tool calls.
    nudges = 0
    messages.append(reply)
    executed_names: list[str] = []
    for tc in tool_calls:
      fn_name = str((tc.get("function") or {}).get("name") or "")
      executed_names.append(fn_name)
      parsed = _parse_tool_args(tc)
      if isinstance(parsed, str):
        result_text = parsed
      else:
        await session.log(f"tool:{fn_name} {json.dumps(parsed)[:180]}")
        try:
          result_text = await execute_tool(fn_name, parsed)
        except taskbridge.Cancelled:
          raise
        except Exception as exc:  # pylint: disable=broad-exception-caught
          result_text = f"error: {type(exc).__name__}: {redact_secrets(str(exc))[:500]}"
      messages.append({
          "role": "tool",
          "tool_call_id": tc["id"],
          "content": result_text,
      })

    # Attach any governed images cleanly in a follow-up user content block.
    if pending_images:
      blocks: list[dict[str, Any]] = []
      for img in pending_images:
        blocks.append({"type": "text", "text": img["note"]})
        blocks.append({"type": "image_url", "image_url": {"url": img["data_uri"]}})
      messages.append({"role": "user", "content": blocks})
      pending_images.clear()

    last_tool_names = executed_names
    if left is not None:
      messages[-1]["content"] = (
          messages[-1]["content"] + f"\n[time left: {max(0, int(left // 60))} min | tokens: {total_tokens_used:,}]"
          if isinstance(messages[-1].get("content"), str)
          else messages[-1]["content"]
      )
