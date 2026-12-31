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

"""ReflexGrad Recovery & Checkpoint Rollback Manager.

Prevents endless edit/fail token blowups by tracking:
  - Per-file edit counts
  - Normalized error/gate failure signatures
  - Consecutive stalled loops (default threshold: `MAX_STALL_LOOPS = 3`)
  - In-memory snapshots of edited text files (<= 2 MB) for clean rollback

When a failure signature repeats `max_stalls` times (or the same file is edited
repetitively without resolving a failing gate), ReflexGrad generates a focused
causal diagnosis & rollback recommendation forcing a strategy pivot.
"""

from __future__ import annotations

import collections
import dataclasses
import hashlib
import os
import re
from typing import Any

MAX_SNAPSHOT_BYTES = 2_000_000
MAX_SNAPSHOTS = 16


def _normalize_signature(text: str) -> str:
  """Normalizes transient line numbers/hex addresses so identical failures match."""
  s = str(text or "").strip().lower()
  s = re.sub(r"0x[0-9a-f]+", "<hex>", s)
  s = re.sub(r"line\s+\d+", "line <n>", s)
  s = re.sub(r"\b\d{4,}\b", "<num>", s)
  s = re.sub(r"\s+", " ", s)[:300]
  return hashlib.sha1(s.encode("utf-8", "replace")).hexdigest()[:12]


@dataclasses.dataclass
class ReflexEvent:
  """Action returned by `ReflexRecovery` when a stall is detected."""

  triggered: bool
  reason: str = ""
  diagnosis_prompt: str = ""
  rollback_path: str | None = None
  rollback_content: str | None = None


class ReflexRecovery:
  """Tracks edit thrashing & consecutive gate failures with ReflexGrad recovery."""

  def __init__(self, max_stalls: int | None = None, max_file_edits: int = 6):
    self.max_stalls = int(max_stalls if max_stalls is not None else os.environ.get("MAX_STALL_LOOPS", "3"))
    self.max_file_edits = max_file_edits
    self.file_edits: collections.Counter[str] = collections.Counter()
    self.error_counts: collections.Counter[str] = collections.Counter()
    self.recent_errors: list[tuple[str, str]] = []  # (sig, preview)
    self.consecutive_gate_failures: int = 0
    self.last_gate_sig: str = ""
    self.rollbacks_triggered: int = 0
    self._checkpoints: dict[str, str] = {}  # path -> last known text content
    self._checkpoint_order: list[str] = []

  def snapshot_file(self, path: str, content: str) -> None:
    """Stores a bounded in-memory checkpoint before modifying a file."""
    if not path or content is None:
      return
    raw_len = len(content.encode("utf-8", "replace"))
    if raw_len > MAX_SNAPSHOT_BYTES:
      return
    if path not in self._checkpoints:
      if len(self._checkpoint_order) >= MAX_SNAPSHOTS:
        oldest = self._checkpoint_order.pop(0)
        self._checkpoints.pop(oldest, None)
      self._checkpoint_order.append(path)
    self._checkpoints[path] = content

  def get_checkpoint(self, path: str) -> str | None:
    return self._checkpoints.get(path)

  def record_file_edit(self, path: str) -> ReflexEvent:
    """Tracks edits per file; flags excessive thrashing on a single file."""
    if not path:
      return ReflexEvent(triggered=False)
    self.file_edits[path] += 1
    count = self.file_edits[path]
    if count >= self.max_file_edits and count % self.max_stalls == 0:
      ckpt = self.get_checkpoint(path)
      self.rollbacks_triggered += 1
      return ReflexEvent(
          triggered=True,
          reason=f"edit_thrash:{path}:{count}",
          rollback_path=path if ckpt is not None else None,
          rollback_content=ckpt,
          diagnosis_prompt=(
              f"### ReflexGrad Recovery Alert (Edit Thrashing on `{path}`)\n"
              f"You have edited `{path}` **{count} times** without stabilizing the task.\n"
              "STOP applying incremental patches. Perform a brief causal diagnosis:\n"
              "1. State the exact root cause why previous edits did not hold.\n"
              "2. Inspect the original inputs/constraints once rather than guessing.\n"
              "3. Replace the broken logic with a clean, verified implementation in one pass."
          ),
      )
    return ReflexEvent(triggered=False)

  def record_command_outcome(self, command: str, exit_code: int, output: str) -> ReflexEvent:
    """Tracks repeated failing shell/tool error signatures."""
    if exit_code == 0:
      # Reset recent error streak on successful command.
      self.recent_errors.clear()
      return ReflexEvent(triggered=False)

    sig = _normalize_signature(output or f"exit:{exit_code}")
    preview = (output or f"exit code {exit_code}").strip()[:280]
    self.error_counts[sig] += 1
    self.recent_errors.append((sig, preview))
    if len(self.recent_errors) > 10:
      self.recent_errors.pop(0)

    streak = 0
    for s, _ in reversed(self.recent_errors):
      if s == sig:
        streak += 1
      else:
        break

    if streak >= self.max_stalls:
      self.rollbacks_triggered += 1
      self.recent_errors.clear()
      return ReflexEvent(
          triggered=True,
          reason=f"repeated_error:{sig}:{streak}",
          diagnosis_prompt=(
              f"### ReflexGrad Recovery Alert ({streak} Consecutive Identical Failures)\n"
              f"Last command: `{command[:180]}`\n"
              f"Repeated error snippet:\n```\n{preview}\n```\n"
              "You are **prohibited** from retrying the same command/strategy.\n"
              "Identify: (a) what assumption is false, (b) what alternative tool/library/formula works, "
              "and (c) verify the fix on a minimal test case before regenerating deliverables."
          ),
      )
    return ReflexEvent(triggered=False)

  def record_gate_result(self, passed: bool, failure_summary: str) -> ReflexEvent:
    """Tracks consecutive deterministic verification gate failures."""
    if passed:
      self.consecutive_gate_failures = 0
      self.last_gate_sig = ""
      return ReflexEvent(triggered=False)

    self.consecutive_gate_failures += 1
    sig = _normalize_signature(failure_summary)
    repeated = (sig == self.last_gate_sig)
    self.last_gate_sig = sig

    if self.consecutive_gate_failures >= self.max_stalls or (repeated and self.consecutive_gate_failures >= 2):
      self.rollbacks_triggered += 1
      # Identify the most-edited deliverable candidate for optional rollback.
      top_file = self.file_edits.most_common(1)[0][0] if self.file_edits else None
      ckpt = self.get_checkpoint(top_file) if top_file else None
      return ReflexEvent(
          triggered=True,
          reason=f"gate_stall:{self.consecutive_gate_failures}:{sig}",
          rollback_path=top_file if ckpt is not None else None,
          rollback_content=ckpt,
          diagnosis_prompt=(
              f"### ReflexGrad Causal Diagnosis (Gate Stalled {self.consecutive_gate_failures}x)\n"
              f"Unresolved verification failures:\n{failure_summary[:1200]}\n\n"
              "Before editing again:\n"
              "1. Re-read the exact failing hard `G`-gate requirement from `constraints.json`.\n"
              "2. Write a 5-line diagnostic script to inspect the actual failing artifact/cell/entity.\n"
              "3. Fix the root cause cleanly (do NOT band-aid symptoms or disable checks)."
          ),
      )
    return ReflexEvent(triggered=False)

  def stats(self) -> dict[str, Any]:
    return {
        "max_stalls": self.max_stalls,
        "total_file_edits": sum(self.file_edits.values()),
        "top_edited_files": self.file_edits.most_common(5),
        "consecutive_gate_failures": self.consecutive_gate_failures,
        "rollbacks_triggered": self.rollbacks_triggered,
    }
