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

"""Constraint Compiler: extracts `constraints.json` before any file generation.

Structures the task contract into four explicit sections aligned with PLE's
scoring function `s = 0.4 * p + 0.6 * G * O'`:
  1. `hard_gates` (`G`-gates): safety, feasibility, code, clash, and format invariants.
  2. `deliverables`: exact container paths, formats, mirror checks (e.g., `/filesystem/...`
     vs `/filesystem/filesystem/...`), and required non-empty/ZIP/IFC/XLSX/DOCX/PDF checks.
  3. `world_state_actions`: email, OpenProject, Nextcloud, or MCP app updates required.
  4. `objectives` (`O`): quantitative cost, performance, or rubric goals.
"""

from __future__ import annotations

import json
import re
from typing import Any

PATH_RE = re.compile(
    r"(?:`|\s|^|[\"'])(\/(?:app|filesystem|workspace|tmp|data|out|output|home)"
    r"[A-Za-z0-9._\-\/]+)"
)
EXT_RE = re.compile(
    r"\.(pdf|docx|xlsx|pptx|ifc|zip|csv|json|yaml|yml|md|txt|py|html|xml|dxf|step|stp)\b",
    re.IGNORECASE,
)

WORLD_ACTION_KEYWORDS = {
    "email": ("email", "reply", "send", "mail", "draft", "inbox", "correspondence", "notify"),
    "openproject": ("openproject", "work package", "ticket", "issue", "close the case", "tracking", "schedule"),
    "nextcloud": ("nextcloud", "upload", "share", "folder", "workspace"),
    "spreadsheet_app": ("spreadsheet", "workbook", "sheet"),
    "document_app": ("document", "memo", "report"),
}

HARD_GATE_PATTERNS = (
    ("clash_free", r"\b(clash[- ]?free|no clash|zero clash|clearance|collision|offset)\b"),
    ("zero_formula_errors", r"\b(xlsx|excel|workbook|spreadsheet|formula|cost study|lcc|takeoff|bom)\b"),
    ("ifc_geometry", r"\b(\.ifc|ifc4|bim|revit|site model|routing)\b"),
    ("code_compliance", r"\b(code|asce|aisc|aci|nfpa|ibc|nec|ashrae|ieee|osha|regulation|specification|section\s+\d+)\b"),
    ("unit_dimensional", r"\b(unit|kn|kip|psi|psf|mpa|kpa|gpm|cfm|btu|mw|kw|kva|kv|amp|ohm|ft|mm|in\.)\b"),
    ("hard_constraint_g", r"\b(must|shall|required|mandatory|binding|limit|maximum|minimum|do not exceed|at least|no more than)\b"),
    ("signature_stamp", r"\b(sign|signed|stamp|seal|disposition|acceptance record|verified)\b"),
)

CONSTRAINTS_JSON_SCHEMA_NOTE = """Return ONLY valid JSON matching this schema (no markdown fences needed, though fences are tolerated):
{
  "task_summary": "1-2 sentence engineering goal",
  "hard_gates": [
    {"id": "G1", "category": "code|geometry|units|formula|format|safety|completeness", "requirement": "exact invariant", "verification_method": "how to verify deterministically"}
  ],
  "deliverables": [
    {"path": "/abs/container/path", "format": "pdf|docx|xlsx|ifc|zip|py|md|...", "required_non_empty": true, "mirror_warning": false, "notes": "required contents"}
  ],
  "world_state_actions": [
    {"system": "email|openproject|nextcloud|mcp_other", "action": "exact state change or message", "evidence_needed": "ID/confirmation string"}
  ],
  "objectives": [
    {"id": "O1", "metric": "what to optimize", "direction": "minimize|maximize|satisfy", "notes": "baseline or bound if stated"}
  ],
  "engineering_domain": "structural|civil|electrical|mechanical|mixed"
}"""


def build_compiler_prompt(instruction: str, workdir: str, file_listing: str = "", mcp_note: str = "") -> str:
  """Constructs the planning/extraction prompt for the `xhigh` Constraint Compiler."""
  listing_block = f"\n\n### Initial Container Listing (`{workdir}`)\n```\n{file_listing[:6000]}\n```" if file_listing else ""
  mcp_block = f"\n{mcp_note}" if mcp_note else ""
  return (
      "You are the VERITAS-PLE Constraint Compiler. Before creating or editing ANY deliverable, "
      "extract a complete, machine-checkable `constraints.json` from the task instruction and project files.\n\n"
      "Pay special attention to:\n"
      "- Every explicit deliverable path and file format (exact spelling, case, extension).\n"
      "- Any nested `/filesystem/filesystem/` mirror path ambiguity.\n"
      "- Hard constraints (`G`-gates) whose violation caps score at 0.4 (`s = 0.4p + 0.6 G O'`).\n"
      "- Required world-state actions (sending/replying to email, opening/closing OpenProject work packages, Nextcloud updates).\n"
      "- Quantitative optimization objectives (`O`) and unit/code standards.\n\n"
      f"### Task Instruction\n{instruction}{listing_block}{mcp_block}\n\n"
      f"### Output Format\n{CONSTRAINTS_JSON_SCHEMA_NOTE}"
  )


def _strip_json_fences(text: str) -> str:
  """Extracts JSON object text from raw output or markdown fenced blocks."""
  raw = (text or "").strip()
  fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", raw, flags=re.S | re.I)
  if fenced:
    return fenced.group(1).strip()
  start = raw.find("{")
  end = raw.rfind("}")
  if start != -1 and end > start:
    return raw[start : end + 1]
  return raw


def normalize_deliverable_path(path: str, workdir: str = "/app") -> str:
  """Normalizes container path and collapses accidental leading whitespace/punctuation."""
  clean = path.strip().strip("`'\"").rstrip(".,;:)")
  if not clean.startswith("/"):
    base = (workdir or "/app").rstrip("/")
    clean = f"{base}/{clean}"
  while "//" in clean:
    clean = clean.replace("//", "/")
  return clean


def detect_mirror_ambiguity(paths: list[str]) -> list[str]:
  """Flags paths where `/filesystem/filesystem/...` duplicates `/filesystem/...`."""
  flagged = []
  pset = set(paths)
  for p in paths:
    if p.startswith("/filesystem/filesystem/"):
      canonical = "/filesystem/" + p[len("/filesystem/filesystem/"):]
      if canonical in pset or len(paths) == 1:
        flagged.append(p)
  return flagged


def heuristic_extract_constraints(instruction: str, workdir: str = "/app") -> dict[str, Any]:
  """Deterministic fallback extractor used when model JSON is unavailable or incomplete."""
  text = instruction or ""
  lower = text.lower()

  # Extract explicit container paths.
  raw_paths = []
  for match in PATH_RE.finditer(text):
    candidate = normalize_deliverable_path(match.group(1), workdir=workdir)
    if candidate not in raw_paths:
      raw_paths.append(candidate)

  # Also extract standalone filenames like `hello.txt` or `mcp.txt` in prose.
  if not raw_paths:
    for m in re.finditer(r"`([A-Za-z0-9_.\-]+\.(?:txt|md|csv|json|yaml|yml|py|pdf|docx|xlsx|pptx|ifc|zip|html|xml))`", text):
      candidate = normalize_deliverable_path(m.group(1), workdir=workdir)
      if candidate not in raw_paths:
        raw_paths.append(candidate)

  mirrors = set(detect_mirror_ambiguity(raw_paths))
  deliverables = []
  for p in raw_paths:
    ext_m = EXT_RE.search(p)
    fmt = ext_m.group(1).lower() if ext_m else ("dir" if p.endswith("/") else "file")
    deliverables.append({
        "path": p,
        "format": fmt,
        "required_non_empty": True,
        "mirror_warning": p in mirrors,
        "notes": "Extracted heuristically from task instruction.",
    })

  # Extract hard G-gates.
  hard_gates = []
  gid = 1
  for cat, pat in HARD_GATE_PATTERNS:
    if re.search(pat, lower, flags=re.I):
      hard_gates.append({
          "id": f"G{gid}",
          "category": cat,
          "requirement": f"Satisfy all task requirements related to '{cat.replace('_', ' ')}'.",
          "verification_method": "deterministic_gate_check",
      })
      gid += 1
  if not hard_gates:
    hard_gates.append({
        "id": "G1",
        "category": "completeness",
        "requirement": "Deliver exact requested output file(s) with valid format and non-empty content.",
        "verification_method": "deliverable_existence_and_format",
    })

  # Extract world-state actions.
  world_actions = []
  for system, kws in WORLD_ACTION_KEYWORDS.items():
    if system in ("spreadsheet_app", "document_app"):
      continue
    if any(kw in lower for kw in kws):
      world_actions.append({
          "system": system,
          "action": f"Complete any required {system} update described in the task instruction.",
          "evidence_needed": f"Recorded tool output or confirmation for {system}.",
      })

  # Extract objectives.
  objectives = []
  if re.search(r"\b(minimi[sz]e|lowest cost|cheapest|reduce cost|life[- ]?cycle cost|lcc)\b", lower):
    objectives.append({"id": "O1", "metric": "cost", "direction": "minimize", "notes": "Verify against feasible baseline."})
  if re.search(r"\b(maximi[sz]e|optimal|best|highest efficiency|capacity)\b", lower):
    objectives.append({"id": f"O{len(objectives) + 1}", "metric": "performance", "direction": "maximize", "notes": "Subject to all hard G-gates."})
  if not objectives:
    objectives.append({"id": "O1", "metric": "rubric_and_accuracy", "direction": "satisfy", "notes": "Complete, auditable, code-compliant engineering package."})

  # Detect domain.
  domain = "mixed"
  domain_scores = {
      "structural": len(re.findall(r"\b(beam|column|diaphragm|seismic|wind|shear wall|deck|eor|steel|footing)\b", lower)),
      "civil": len(re.findall(r"\b(soil|clay|settlement|grading|drainage|spillway|shoring|compaction|excavation|site|street[- ]?tree|surety)\b", lower)),
      "electrical": len(re.findall(r"\b(kv|lv|mv|cable|ampacity|duct|feeder|solar|pv|backfeed|interconnection|division 26|breaker|panel|takeoff)\b", lower)),
      "mechanical": len(re.findall(r"\b(hvac|cooling|chilled|piping|busway|mep|sprinkler|fire|les|mesh|furnace|condenser|flush|passivation)\b", lower)),
  }
  best_domain, best_score = max(domain_scores.items(), key=lambda kv: kv[1])
  if best_score > 0:
    domain = best_domain

  return {
      "task_summary": text.strip().splitlines()[0][:240] if text.strip() else "Engineering task",
      "hard_gates": hard_gates,
      "deliverables": deliverables,
      "world_state_actions": world_actions,
      "objectives": objectives,
      "engineering_domain": domain,
      "source": "heuristic",
  }


def parse_or_fallback_constraints(raw_output: str, instruction: str, workdir: str = "/app") -> dict[str, Any]:
  """Parses model-generated `constraints.json`, merging missing fields from heuristics."""
  fallback = heuristic_extract_constraints(instruction, workdir=workdir)
  candidate_text = _strip_json_fences(raw_output)
  try:
    parsed = json.loads(candidate_text)
    if not isinstance(parsed, dict):
      return fallback
  except (ValueError, TypeError):
    return fallback

  deliverables = []
  seen_paths: set[str] = set()
  for item in parsed.get("deliverables") or []:
    if isinstance(item, str):
      p = normalize_deliverable_path(item, workdir=workdir)
      if p not in seen_paths:
        seen_paths.add(p)
        ext_m = EXT_RE.search(p)
        deliverables.append({
            "path": p,
            "format": ext_m.group(1).lower() if ext_m else "file",
            "required_non_empty": True,
            "mirror_warning": False,
            "notes": "",
        })
    elif isinstance(item, dict) and item.get("path"):
      p = normalize_deliverable_path(str(item["path"]), workdir=workdir)
      if p not in seen_paths:
        seen_paths.add(p)
        ext_m = EXT_RE.search(p)
        deliverables.append({
            "path": p,
            "format": str(item.get("format") or (ext_m.group(1).lower() if ext_m else "file")).lower(),
            "required_non_empty": bool(item.get("required_non_empty", True)),
            "mirror_warning": bool(item.get("mirror_warning", False)),
            "notes": str(item.get("notes") or ""),
        })

  # Ensure heuristic-discovered exact paths aren't accidentally dropped.
  if not deliverables:
    deliverables = fallback["deliverables"]
  else:
    mirrors = set(detect_mirror_ambiguity([d["path"] for d in deliverables]))
    for d in deliverables:
      if d["path"] in mirrors:
        d["mirror_warning"] = True

  hard_gates = parsed.get("hard_gates") if isinstance(parsed.get("hard_gates"), list) and parsed.get("hard_gates") else fallback["hard_gates"]
  world_actions = parsed.get("world_state_actions") if isinstance(parsed.get("world_state_actions"), list) else fallback["world_state_actions"]
  objectives = parsed.get("objectives") if isinstance(parsed.get("objectives"), list) and parsed.get("objectives") else fallback["objectives"]

  return {
      "task_summary": str(parsed.get("task_summary") or fallback["task_summary"]),
      "hard_gates": hard_gates,
      "deliverables": deliverables,
      "world_state_actions": world_actions,
      "objectives": objectives,
      "engineering_domain": str(parsed.get("engineering_domain") or fallback["engineering_domain"]),
      "source": "model+validated",
  }


def format_constraints_brief(constraints: dict[str, Any]) -> str:
  """Formats compiled constraints compactly for Worker & PreCompletionGate prompts."""
  lines = [
      f"**Domain**: `{constraints.get('engineering_domain', 'mixed')}`",
      f"**Summary**: {constraints.get('task_summary', '')}",
      "",
      "### Deliverables",
  ]
  for d in constraints.get("deliverables") or []:
    mirror = " [MIRROR WARNING: check canonical path]" if d.get("mirror_warning") else ""
    lines.append(f"- `{d['path']}` ({d.get('format', 'file')}){mirror} — {d.get('notes', '')}".rstrip(" — "))
  lines.append("\n### Hard G-Gates (ALL must pass)")
  for g in constraints.get("hard_gates") or []:
    if isinstance(g, dict):
      lines.append(f"- **{g.get('id', 'G')}** [{g.get('category', 'gate')}]: {g.get('requirement', '')}")
    else:
      lines.append(f"- {g}")
  if constraints.get("world_state_actions"):
    lines.append("\n### World-State Actions")
    for a in constraints["world_state_actions"]:
      if isinstance(a, dict):
        lines.append(f"- [{a.get('system', 'app')}] {a.get('action', '')}")
  if constraints.get("objectives"):
    lines.append("\n### Objectives (O)")
    for o in constraints["objectives"]:
      if isinstance(o, dict):
        lines.append(f"- **{o.get('id', 'O')}** ({o.get('direction', 'satisfy')} {o.get('metric', '')}): {o.get('notes', '')}".rstrip(": "))
  return "\n".join(lines)
