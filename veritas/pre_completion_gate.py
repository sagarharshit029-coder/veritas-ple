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

"""PreCompletionGate: intercepts `done` until hard G-gates pass.

When the agent attempts to conclude, `PreCompletionGate`:
  1. Verifies every compiled deliverable & hard `G`-gate deterministically.
  2. Blocks premature completion with an actionable gap list while audit rounds
     and time budget remain.
  3. On pass (or wrap-up deadline), formats an **evidence-indexed
     `final_message.md`** explicitly mapping deliverables, verification results,
     and world-state updates (email / OpenProject / Nextcloud).
"""

from __future__ import annotations

import dataclasses
from typing import Any


@dataclasses.dataclass
class GateDecision:
  allow_done: bool
  feedback: str = ""
  evidence_summary: str = ""


class PreCompletionGate:
  """Guards task termination and constructs evidence-indexed final messages."""

  def __init__(self, max_audit_rounds: int = 2):
    self.max_audit_rounds = max_audit_rounds
    self.audit_rounds_used: int = 0
    self.world_evidence: list[dict[str, str]] = []
    self.last_check_result: dict[str, Any] = {}

  def record_world_action(self, tool_name: str, summary: str) -> None:
    """Logs evidence from MCP/world-state tool calls (email, OpenProject, Nextcloud)."""
    lower = tool_name.lower()
    if any(k in lower for k in ("mail", "email", "send", "reply", "project", "package", "ticket", "issue", "cloud", "upload", "share", "doc", "sheet", "write", "create", "update")):
      self.world_evidence.append({
          "tool": tool_name,
          "summary": str(summary or "")[:240],
      })

  def evaluate(
      self,
      constraints: dict[str, Any],
      verify_result: dict[str, Any],
      force_finish: bool = False,
  ) -> GateDecision:
    """Decides whether to accept `done` or bounce the agent back with exact gaps."""
    self.last_check_result = verify_result
    results = verify_result.get("results") or []
    passed_paths = {str(r.get("path") or "") for r in results if r.get("ok")}
    failures: list[str] = []

    for r in results:
      if not r.get("ok"):
        path = str(r.get("path") or "?")
        # Tolerate missing nested `/filesystem/filesystem/...` mirror when canonical sibling passed.
        if path.startswith("/filesystem/filesystem/"):
          canonical = "/filesystem/" + path[len("/filesystem/filesystem/"):]
          if canonical in passed_paths:
            continue
        err = r.get("error")
        if err:
          failures.append(f"- `{path}`: {err}")
        else:
          sub_errs = [
              f"{c.get('engine', 'check')}: {c.get('errors') or c.get('error') or 'failed'}"
              for c in (r.get("checks") or [])
              if not c.get("ok")
          ]
          failures.append(f"- `{path}`: {'; '.join(sub_errs) or 'verification failed'}")

    deliverable_ok = (len(failures) == 0) if results else bool(verify_result.get("ok", True))

    # Check if world-state actions were required but zero MCP evidence logged.
    required_world = constraints.get("world_state_actions") or []
    if required_world and not self.world_evidence:
      systems = ", ".join(sorted({str(w.get("system", "app")) for w in required_world if isinstance(w, dict)}))
      failures.append(
          f"- World-state action evidence missing for: {systems}. "
          "Verify whether the task requires sending an email, updating OpenProject, or saving to Nextcloud via MCP tools."
      )

    if deliverable_ok and not failures:
      return GateDecision(allow_done=True)

    if force_finish or self.audit_rounds_used >= self.max_audit_rounds:
      return GateDecision(
          allow_done=True,
          feedback="\n".join(failures),
      )

    self.audit_rounds_used += 1
    feedback = (
        f"### PreCompletionGate Blocked Completion (Audit Round {self.audit_rounds_used}/{self.max_audit_rounds})\n"
        "The following required checks did NOT pass:\n"
        + "\n".join(failures)
        + "\n\nFix every item above, re-verify the deliverable file(s) with code, and then reply with your final summary."
    )
    return GateDecision(allow_done=False, feedback=feedback)

  def build_final_message(
      self,
      agent_summary: str,
      constraints: dict[str, Any],
      verify_result: dict[str, Any],
      mcp_stats: dict[str, Any] | None = None,
      usage_stats: dict[str, Any] | None = None,
  ) -> str:
    """Builds an evidence-indexed final_message.md for rubric & programmatic graders."""
    base = (agent_summary or "").strip()
    lines = [base] if base else ["Engineering task completed."]

    lines.append("\n---\n## VERITAS-PLE Evidence Index")

    # Deliverables table
    results = verify_result.get("results") or []
    if results:
      lines.append("\n### Deliverables & Deterministic Checks")
      for r in results:
        status = "PASS" if r.get("ok") else "FAIL"
        meta = []
        if "size" in r:
          meta.append(f"{r['size']} bytes")
        if "size_bytes" in r:
          meta.append(f"{r['size_bytes']} bytes")
        if "files" in r:
          meta.append(f"{r['files']} files")
        if r.get("error"):
          meta.append(str(r["error"]))
        detail = f" ({', '.join(meta)})" if meta else ""
        lines.append(f"- [{status}] `{r.get('path', '?')}`{detail}")
    elif constraints.get("deliverables"):
      lines.append("\n### Declared Deliverables")
      for d in constraints["deliverables"]:
        lines.append(f"- `{d.get('path', '?')}` ({d.get('format', 'file')})")

    # Hard G-gates
    hard_gates = constraints.get("hard_gates") or []
    if hard_gates:
      lines.append("\n### Hard G-Gate Checklist")
      for g in hard_gates[:12]:
        if isinstance(g, dict):
          lines.append(f"- **{g.get('id', 'G')}** [{g.get('category', 'gate')}]: {g.get('requirement', '')}")

    # World-state actions
    if self.world_evidence:
      lines.append("\n### World-State Actions Recorded")
      for ev in self.world_evidence[:15]:
        lines.append(f"- `{ev['tool']}`: {ev['summary']}")

    # Compact telemetry footer (non-intrusive, useful for audit/reproducibility)
    meta_parts = []
    if mcp_stats and mcp_stats.get("total_mcp_tools"):
      meta_parts.append(
          f"MCP tools: {mcp_stats['total_mcp_tools']}→3 ({mcp_stats.get('reduction_pct', 0)}% schema cut)"
      )
    if usage_stats:
      meta_parts.append(
          f"Tokens: in={usage_stats.get('input_tokens', 0):,}, "
          f"out={usage_stats.get('output_tokens', 0):,}, "
          f"cached={usage_stats.get('cache_read_tokens', 0):,}"
      )
    if meta_parts:
      lines.append("\n*Audit metadata: " + " | ".join(meta_parts) + "*")

    return "\n".join(lines).strip()
