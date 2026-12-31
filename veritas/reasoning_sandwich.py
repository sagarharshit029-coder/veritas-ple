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

"""Reasoning Sandwich, Image-Payload Governor, and Tool-Output Compactor.

1. **Reasoning Sandwich**: Routes `reasoning_effort` adaptively by stage:
   - `plan` / `constraints`: `xhigh` (deep upfront constraint decomposition)
   - `routine`: `medium` (fast parsing, directory listing, BM25 lookup)
   - `exec`: `high` (engineering calculation & deliverable authoring)
   - `audit`: `xhigh` (independent verification & gap diagnosis)
   Automatically clamps to the active model's allowed effort set (never sends
   `xhigh` to models that reject it).
2. **Image-Payload Governor**: Caps dimensions (`IMAGE_MAX_DIM`, default 1600px),
   re-encodes oversized PNG/JPEG/WebP renders (`IMAGE_MAX_BYTES`, default 1.5 MB),
   and limits total inline image attachments (`MAX_IMAGE_ATTACHMENTS`, default 8)
   so MEP/drawing tasks never hit provider payload caps or blow up token cost.
3. **Tool-Output Compactor**: Any tool output > `TOOL_OUTPUT_MAX_BYTES` (default
   8,192 bytes) is compacted with head/tail slices and an explicit note pointing
   to disk redirection when needed, keeping prompt context tight under the 100M
   token cap.
"""

from __future__ import annotations

import base64
import io
import os
import re
from typing import Any

ROUTINE_TOOLS = frozenset({"search_tools", "inspect_tool", "read_file"})


class ReasoningSandwich:
  """Adaptive reasoning_effort router + token budget tracker."""

  def __init__(
      self,
      model_name: str,
      plan_effort: str | None = None,
      exec_effort: str | None = None,
      routine_effort: str | None = None,
      audit_effort: str | None = None,
  ):
    self.model_name = model_name.lower()
    self.plan_effort = plan_effort or os.environ.get("REASONING_PLAN", "xhigh")
    self.exec_effort = exec_effort or os.environ.get("REASONING_EXEC", "high")
    self.routine_effort = routine_effort or os.environ.get("REASONING_ROUTINE", "medium")
    self.audit_effort = audit_effort or os.environ.get("REASONING_AUDIT", "xhigh")
    self.allowed = self._allowed_efforts(self.model_name)
    self.calls_by_effort: dict[str, int] = {}

  @staticmethod
  def _allowed_efforts(model_lower: str) -> tuple[str, ...]:
    if "gemini-4-neon" in model_lower or "gemini-4-hydrogen" in model_lower:
      return ("low", "medium", "high", "xhigh")
    if "gemini-helium" in model_lower:
      return ("minimal", "low", "medium", "high", "xhigh")
    if "gemini-4-argon" in model_lower or "gemini-4-carbon" in model_lower:
      return ("low", "medium", "high")
    if "gemini" in model_lower or "gpt-oss" in model_lower:
      return ("low", "medium", "high")
    if "claude" in model_lower or "glm" in model_lower:
      return ("low", "medium", "high", "max")
    return ("low", "medium", "high")

  def _clamp(self, requested: str) -> str:
    req = str(requested or "high").lower().strip()
    if req in self.allowed:
      return req
    if req in ("xhigh", "max"):
      return self.allowed[-1]
    if req == "minimal" and "low" in self.allowed:
      return "low"
    return "high" if "high" in self.allowed else self.allowed[-1]

  def effort_for_stage(
      self,
      stage: str,
      last_tool_names: list[str] | None = None,
      near_token_budget: bool = False,
  ) -> str:
    """Chooses optimal reasoning_effort for the upcoming model turn."""
    st = stage.lower()
    if st in ("plan", "constraints"):
      chosen = self.plan_effort
    elif st == "audit":
      chosen = self.audit_effort
    elif st == "wrapup":
      chosen = self.routine_effort
    elif near_token_budget:
      # Preserve budget when approaching the 100M token cap.
      chosen = self.routine_effort
    elif last_tool_names and all(n in ROUTINE_TOOLS for n in last_tool_names):
      chosen = self.routine_effort
    else:
      chosen = self.exec_effort

    final = self._clamp(chosen)
    self.calls_by_effort[final] = self.calls_by_effort.get(final, 0) + 1
    return final

  def stats(self) -> dict[str, int]:
    return dict(self.calls_by_effort)


class ImagePayloadGovernor:
  """Caps image dimensions, byte size, and inline attachment count."""

  def __init__(
      self,
      max_dim: int | None = None,
      max_bytes: int | None = None,
      max_attachments: int | None = None,
  ):
    self.max_dim = int(max_dim if max_dim is not None else os.environ.get("IMAGE_MAX_DIM", "1600"))
    self.max_bytes = int(max_bytes if max_bytes is not None else os.environ.get("IMAGE_MAX_BYTES", "1500000"))
    self.max_attachments = int(
        max_attachments if max_attachments is not None else os.environ.get("MAX_IMAGE_ATTACHMENTS", "8")
    )
    self.attachments_seen: int = 0
    self.bytes_saved: int = 0

  @staticmethod
  def _detect_mime(raw: bytes) -> str:
    if raw.startswith(b"\x89PNG"):
      return "image/png"
    if raw.startswith(b"\xff\xd8\xff"):
      return "image/jpeg"
    if raw.startswith(b"RIFF") and raw[8:12] == b"WEBP":
      return "image/webp"
    if raw.startswith(b"GIF8"):
      return "image/gif"
    return "application/octet-stream"

  def govern(self, raw_bytes: bytes, path: str = "") -> dict[str, Any]:
    """Processes an image payload; returns status dict with optional base64 data URI."""
    orig_len = len(raw_bytes)
    mime = self._detect_mime(raw_bytes)
    if self.attachments_seen >= self.max_attachments:
      return {
          "ok": False,
          "dropped": True,
          "reason": f"Image attachment cap reached ({self.max_attachments}); inspect via python3/OCR or text crop.",
          "original_bytes": orig_len,
          "final_bytes": 0,
      }

    data = raw_bytes
    out_mime = mime
    resized = False

    if orig_len > self.max_bytes or True:
      try:
        from PIL import Image  # type: ignore
        with Image.open(io.BytesIO(raw_bytes)) as img:
          w, h = img.size
          if max(w, h) > self.max_dim:
            scale = self.max_dim / float(max(w, h))
            new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
            img = img.resize(new_size, Image.Resampling.LANCZOS)
            resized = True
          # Re-encode if resized or over byte budget, choosing smallest valid encoding.
          if resized or orig_len > self.max_bytes:
            rgb = img.convert("RGB") if img.mode not in ("RGB", "L") else img
            candidates: list[tuple[bytes, str]] = []
            # Try PNG first for sharp engineering line-art/text when reasonably sized.
            if orig_len <= self.max_bytes * 2 and mime == "image/png":
              png_buf = io.BytesIO()
              img.save(png_buf, format="PNG", optimize=True)
              if png_buf.tell() <= self.max_bytes:
                candidates.append((png_buf.getvalue(), "image/png"))
            for quality in (85, 72, 60, 48):
              jpg_buf = io.BytesIO()
              rgb.save(jpg_buf, format="JPEG", quality=quality, optimize=True)
              if jpg_buf.tell() <= self.max_bytes:
                candidates.append((jpg_buf.getvalue(), "image/jpeg"))
                break
              data = jpg_buf.getvalue()
              out_mime = "image/jpeg"
            if candidates:
              data, out_mime = min(candidates, key=lambda pair: len(pair[0]))
            # Final shrink pass if still over byte cap.
            if len(data) > self.max_bytes:
              smaller = rgb.resize((max(1, rgb.width // 2), max(1, rgb.height // 2)), Image.Resampling.LANCZOS)
              buf = io.BytesIO()
              smaller.save(buf, format="JPEG", quality=60, optimize=True)
              data = buf.getvalue()
              out_mime = "image/jpeg"
              resized = True
      except ImportError:
        if orig_len > self.max_bytes:
          return {
              "ok": False,
              "dropped": True,
              "reason": f"Image {path or 'payload'} is {orig_len} bytes (> {self.max_bytes} limit) and Pillow is unavailable to resize.",
              "original_bytes": orig_len,
              "final_bytes": 0,
          }
      except Exception as exc:  # pylint: disable=broad-exception-caught
        if orig_len > self.max_bytes:
          return {
              "ok": False,
              "dropped": True,
              "reason": f"Failed to decode oversized image ({type(exc).__name__}).",
              "original_bytes": orig_len,
              "final_bytes": 0,
          }

    if len(data) > self.max_bytes:
      return {
          "ok": False,
          "dropped": True,
          "reason": f"Image still {len(data)} bytes after downscaling (cap {self.max_bytes}).",
          "original_bytes": orig_len,
          "final_bytes": 0,
      }

    self.attachments_seen += 1
    self.bytes_saved += max(0, orig_len - len(data))
    b64 = base64.b64encode(data).decode("ascii")
    return {
        "ok": True,
        "dropped": False,
        "resized": resized,
        "mime_type": out_mime,
        "original_bytes": orig_len,
        "final_bytes": len(data),
        "data_uri": f"data:{out_mime};base64,{b64}",
    }


def compact_tool_output(
    text: str,
    max_bytes: int | None = None,
    overflow_hint: str = "",
) -> str:
  """Compacts tool output strictly to <= `max_bytes` UTF-8 bytes with head/tail slices."""
  limit = int(max_bytes if max_bytes is not None else os.environ.get("TOOL_OUTPUT_MAX_BYTES", "8192"))
  raw = str(text or "")
  encoded = raw.encode("utf-8", "replace")
  if len(encoded) <= limit:
    return raw

  total_bytes = len(encoded)
  total_lines = raw.count("\n") + 1
  note = (
      f"\n\n[... VERITAS compactor truncated {total_bytes} bytes ({total_lines} lines) to <= {limit} bytes"
      f"{'; ' + overflow_hint if overflow_hint else '; redirect large output to /tmp/out.txt and inspect slices'} ...]\n\n"
  )
  note_bytes = len(note.encode("utf-8"))
  budget = max(256, limit - note_bytes)
  head_budget = int(budget * 0.62)
  tail_budget = max(128, budget - head_budget)

  head = encoded[:head_budget].decode("utf-8", "ignore")
  tail = encoded[-tail_budget:].decode("utf-8", "ignore")
  out = head + note + tail
  # Guarantee strict byte ceiling even after boundary adjustments.
  while len(out.encode("utf-8")) > limit and len(tail) > 64:
    tail = tail[16:]
    out = head + note + tail
  return out


def estimate_messages_tokens(messages: list[dict[str, Any]]) -> int:
  """Fast conservative token estimate across OpenAI chat message history."""
  total_chars = 0
  for msg in messages:
    content = msg.get("content")
    if isinstance(content, str):
      total_chars += len(content)
    elif isinstance(content, list):
      for block in content:
        if isinstance(block, dict):
          if block.get("type") == "text":
            total_chars += len(str(block.get("text") or ""))
          elif block.get("type") == "image_url":
            total_chars += 1600  # ~400-1000 tokens per governed image estimate
    for tc in msg.get("tool_calls") or []:
      if isinstance(tc, dict):
        fn = tc.get("function") or {}
        total_chars += len(str(fn.get("name") or "")) + len(str(fn.get("arguments") or ""))
  return max(1, (total_chars + 3) // 4)


def prune_old_tool_outputs(
    messages: list[dict[str, Any]],
    keep_recent: int = 10,
    stub_chars: int = 400,
) -> int:
  """Shortens older tool outputs in place while preserving assistant thought signatures."""
  tool_indices = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
  if len(tool_indices) <= keep_recent:
    return 0
  target = tool_indices[:-keep_recent]
  pruned = 0
  for idx in target:
    content = str(messages[idx].get("content") or "")
    if len(content) > stub_chars + 80:
      messages[idx] = {
          **messages[idx],
          "content": content[:stub_chars] + "\n[... pruned from context; re-run tool if needed ...]",
      }
      pruned += 1
  return pruned


def strip_think_tags(text: str) -> str:
  """Removes stray `<think>...</think>` blocks from visible text replies."""
  return re.sub(r"<think>.*?(</think>|$)", "", text or "", flags=re.S).strip()
