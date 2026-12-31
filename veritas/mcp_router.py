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

"""Dynamic BM25 MCP Tool Router.

Compresses large task MCP tool catalogs (e.g., 144–264+ Archipelago tools adding
~40k–75k input tokens per turn if loaded eagerly) into **3 compact meta-tools**:
  1. `search_tools(query, top_k=8, server=None)`
  2. `inspect_tool(tool_name)`
  3. `call_mcp_tool(tool_name, arguments)`

Tracks exact schema character & estimated token savings per turn so telemetry
can quantify efficiency gains on the Pareto frontier.
"""

from __future__ import annotations

import collections
import dataclasses
import json
import math
import re
from typing import Any

TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
  """Splits camelCase, snake_case, and hyphenated identifiers into lowercase tokens."""
  expanded = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(text))
  return [tok for tok in TOKEN_RE.findall(expanded.lower()) if len(tok) > 1 or tok.isdigit()]


def _estimate_tokens(obj: Any) -> int:
  """Conservative character-based token estimate (~4 chars/token)."""
  raw = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)
  return max(1, (len(raw) + 3) // 4)


META_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_tools",
            "description": (
                "Search the task's MCP application tools (email, documents, spreadsheets, "
                "OpenProject, Nextcloud, CAD, etc.) using BM25 keyword search. Returns ranked "
                "tool names and concise descriptions."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Keywords describing the action or entity (e.g., 'send email', 'read spreadsheet').",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of matches to return (1-20, default 8).",
                    },
                    "server": {
                        "type": "string",
                        "description": "Optional MCP server name filter.",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_tool",
            "description": (
                "Return the full JSON parameter schema and description of one specific MCP tool "
                "before calling it with call_mcp_tool."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "tool_name": {
                        "type": "string",
                        "description": "Exact qualified tool name returned by search_tools (e.g., 'apps__secret_word').",
                    },
                },
                "required": ["tool_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "call_mcp_tool",
            "description": "Invoke one of the task's MCP tools inside the task container.",
            "parameters": {
                "type": "object",
                "properties": {
                    "tool_name": {
                        "type": "string",
                        "description": "Exact qualified tool name (e.g., 'apps__secret_word').",
                    },
                    "arguments": {
                        "type": "object",
                        "description": "JSON object matching the tool's inputSchema.",
                    },
                },
                "required": ["tool_name", "arguments"],
            },
        },
    },
]


@dataclasses.dataclass
class IndexedTool:
  """One registered MCP tool indexed for BM25 retrieval."""

  qualified_name: str
  server_name: str
  raw_name: str
  description: str
  input_schema: dict[str, Any]
  tokens: list[str]
  tf: dict[str, int]
  length: int
  client: Any = None


class BM25MCPRouter:
  """Indexes MCP tools from 1+ task servers and exposes 3 meta-tools."""

  def __init__(self, k1: float = 1.5, b: float = 0.75):
    self.k1 = k1
    self.b = b
    self._tools: dict[str, IndexedTool] = {}
    self._aliases: dict[str, list[str]] = collections.defaultdict(list)
    self._df: dict[str, int] = collections.defaultdict(int)
    self._avgdl: float = 0.0
    self._dirty: bool = True
    self.calls_made: int = 0
    self.searches_made: int = 0
    self.inspections_made: int = 0
    self.servers_summary: dict[str, int] = collections.Counter()

  @property
  def total_tools(self) -> int:
    return len(self._tools)

  def register_server(self, server_name: str, tools: list[dict[str, Any]], client: Any = None) -> int:
    """Registers all tool definitions from one MCP server."""
    added = 0
    for raw in tools:
      if not isinstance(raw, dict):
        continue
      raw_name = str(raw.get("name") or "").strip()
      if not raw_name:
        continue
      qualified = f"{server_name}__{raw_name}"
      description = str(raw.get("description") or "").strip()
      schema = raw.get("inputSchema") if isinstance(raw.get("inputSchema"), dict) else {"type": "object", "properties": {}}
      props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
      prop_text = " ".join(
          f"{pname} {pname} {pmeta.get('description', '') if isinstance(pmeta, dict) else ''}"
          for pname, pmeta in props.items()
      )
      # Boost tool name & server name by repeating tokens.
      doc = f"{server_name} {raw_name} {raw_name} {raw_name} {description} {prop_text}"
      toks = _tokenize(doc)
      tf = dict(collections.Counter(toks))
      entry = IndexedTool(
          qualified_name=qualified,
          server_name=server_name,
          raw_name=raw_name,
          description=description,
          input_schema=schema,
          tokens=toks,
          tf=tf,
          length=len(toks),
          client=client,
      )
      if qualified not in self._tools:
        added += 1
        self.servers_summary[server_name] += 1
      self._tools[qualified] = entry
      if qualified not in self._aliases[raw_name]:
        self._aliases[raw_name].append(qualified)
    self._dirty = True
    return added

  def _rebuild_index(self) -> None:
    if not self._dirty:
      return
    df: dict[str, int] = collections.defaultdict(int)
    total_len = 0
    for item in self._tools.values():
      total_len += item.length
      for tok in set(item.tokens):
        df[tok] += 1
    self._df = df
    self._avgdl = (total_len / len(self._tools)) if self._tools else 1.0
    self._dirty = False

  def meta_tools(self) -> list[dict[str, Any]]:
    """Returns the 3 meta-tools when at least one MCP tool is registered."""
    return list(META_TOOLS) if self._tools else []

  def catalog_prompt_note(self) -> str:
    """Produces a compact system-prompt note describing available MCP tools."""
    if not self._tools:
      return ""
    stats = self.compression_stats()
    if self.total_tools <= 12:
      listing = "\n".join(
          f"  - `{t.qualified_name}`: {(t.description or 'No description')[:120]}"
          for t in sorted(self._tools.values(), key=lambda x: x.qualified_name)
      )
      return (
          "\n\nTask MCP tools available (compressed via `search_tools`, `inspect_tool`, "
          f"`call_mcp_tool`; {self.total_tools} tools total):\n{listing}"
      )
    by_server = ", ".join(f"{srv} ({cnt} tools)" for srv, cnt in sorted(self.servers_summary.items()))
    return (
        f"\n\nTask MCP servers ({by_server}; {self.total_tools} tools total, "
        f"compressed {stats['reduction_pct']:.1f}% via BM25 router). "
        "Always use `search_tools` -> `inspect_tool` -> `call_mcp_tool` instead of guessing tool names."
    )

  def _resolve_name(self, name: str) -> IndexedTool | None:
    key = str(name or "").strip()
    if key in self._tools:
      return self._tools[key]
    # Support bare raw name when unambiguous.
    matches = self._aliases.get(key) or []
    if len(matches) == 1:
      return self._tools[matches[0]]
    # Support case-insensitive match.
    lower = key.lower()
    for qname, tool in self._tools.items():
      if qname.lower() == lower:
        return tool
    return None

  def search(self, query: str, top_k: int = 8, server: str | None = None) -> list[dict[str, Any]]:
    """Ranks registered MCP tools using Okapi BM25."""
    self._rebuild_index()
    self.searches_made += 1
    k = max(1, min(int(top_k or 8), 20))
    q_tokens = _tokenize(query)
    n_docs = max(1, len(self._tools))

    candidates = [
        t for t in self._tools.values()
        if not server or t.server_name.lower() == server.strip().lower()
    ]
    if not q_tokens:
      ranked = sorted(candidates, key=lambda t: t.qualified_name)[:k]
      return [
          {
              "tool_name": t.qualified_name,
              "server": t.server_name,
              "description": t.description[:200],
              "required_params": list(t.input_schema.get("required") or []),
              "score": 0.0,
          }
          for t in ranked
      ]

    scored: list[tuple[float, IndexedTool]] = []
    q_raw = str(query).strip().lower()
    for t in candidates:
      score = 0.0
      for tok in q_tokens:
        tf = t.tf.get(tok, 0)
        if tf == 0:
          continue
        df = self._df.get(tok, 0)
        idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
        denom = tf + self.k1 * (1.0 - self.b + self.b * (t.length / (self._avgdl or 1.0)))
        score += idf * (tf * (self.k1 + 1.0)) / denom
      # Exact substring bonus for identifier queries.
      if q_raw and q_raw in t.qualified_name.lower():
        score += 3.0
      elif q_raw and q_raw in t.description.lower():
        score += 1.0
      if score > 0:
        scored.append((score, t))

    scored.sort(key=lambda pair: (-pair[0], pair[1].qualified_name))
    return [
        {
            "tool_name": t.qualified_name,
            "server": t.server_name,
            "description": t.description[:220],
            "required_params": list(t.input_schema.get("required") or []),
            "score": round(s, 4),
        }
        for s, t in scored[:k]
    ]

  def inspect(self, tool_name: str) -> dict[str, Any]:
    """Returns full JSON schema for one tool."""
    self.inspections_made += 1
    entry = self._resolve_name(tool_name)
    if entry is None:
      suggestions = [r["tool_name"] for r in self.search(tool_name, top_k=5)]
      return {
          "ok": False,
          "error": f"Unknown MCP tool '{tool_name}'.",
          "suggestions": suggestions,
      }
    return {
        "ok": True,
        "tool_name": entry.qualified_name,
        "server": entry.server_name,
        "description": entry.description,
        "inputSchema": entry.input_schema,
    }

  async def call(self, tool_name: str, arguments: dict[str, Any] | None = None) -> str:
    """Invokes the resolved MCP tool via its registered client."""
    entry = self._resolve_name(tool_name)
    if entry is None:
      suggestions = [r["tool_name"] for r in self.search(tool_name, top_k=5)]
      return json.dumps({
          "ok": False,
          "error": f"Unknown MCP tool '{tool_name}'.",
          "suggestions": suggestions,
      }, ensure_ascii=False)
    if entry.client is None:
      return json.dumps({"ok": False, "error": f"No MCP client bound for '{entry.qualified_name}'."})
    self.calls_made += 1
    args = arguments if isinstance(arguments, dict) else {}
    result = await entry.client.call_tool(entry.raw_name, args)
    if isinstance(result, str):
      return result
    return json.dumps(result, ensure_ascii=False)

  def compression_stats(self) -> dict[str, Any]:
    """Computes eager vs. routed schema sizes and estimated token savings per turn."""
    eager_payload = [
        {
            "type": "function",
            "function": {
                "name": t.qualified_name[:64],
                "description": t.description,
                "parameters": t.input_schema,
            },
        }
        for t in self._tools.values()
    ]
    eager_chars = len(json.dumps(eager_payload, ensure_ascii=False)) if self._tools else 0
    routed_chars = len(json.dumps(META_TOOLS, ensure_ascii=False)) if self._tools else 0
    eager_tokens = _estimate_tokens(eager_payload) if self._tools else 0
    routed_tokens = _estimate_tokens(META_TOOLS) if self._tools else 0
    saved_tokens = max(0, eager_tokens - routed_tokens)
    reduction_pct = (100.0 * saved_tokens / eager_tokens) if eager_tokens > 0 else 0.0
    return {
        "total_mcp_tools": self.total_tools,
        "meta_tools": 3 if self._tools else 0,
        "eager_chars": eager_chars,
        "routed_chars": routed_chars,
        "eager_tokens_per_turn": eager_tokens,
        "routed_tokens_per_turn": routed_tokens,
        "saved_tokens_per_turn": saved_tokens,
        "reduction_pct": round(reduction_pct, 2),
        "searches_made": self.searches_made,
        "inspections_made": self.inspections_made,
        "calls_made": self.calls_made,
    }
