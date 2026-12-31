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

"""Stage 2 safety guards for VERITAS-PLE.

Enforces:
- Single declared model (prevents HTTP 403 from calling undeclared models).
- Zero provider-hosted tools (prevents HTTP 400 from web/search/code tools).
- No forbidden thinkingBudget parameters for Gemini 4 models (prevents HTTP 400).
- Secret redaction in logs and error strings.
- Zero runtime reads of `artifacts/` folders.
"""

from __future__ import annotations

import os
import re
from typing import Any

# Matches provider-hosted tool types and Gemini tool keys forbidden by PLE.
FORBIDDEN_TOOL_PREFIXES = (
    "web_search",
    "web_fetch",
    "code_execution",
    "code_interpreter",
    "file_search",
    "computer_use",
    "google_search",
    "url_context",
    "enterprise_web_search",
    "mcp",
)

FORBIDDEN_TOOL_KEYS = frozenset({
    "googleSearch",
    "google_search",
    "googleSearchRetrieval",
    "google_search_retrieval",
    "enterpriseWebSearch",
    "enterprise_web_search",
    "urlContext",
    "url_context",
    "codeExecution",
    "code_execution",
    "googleMaps",
    "google_maps",
    "computerUse",
    "computer_use",
    "fileSearch",
    "file_search",
    "retrieval",
})

FORBIDDEN_REQUEST_PARAMS = frozenset({
    "web_search_options",
    "mcp_servers",
    "thinkingBudget",
    "thinking_budget",
    "budget_tokens",
})

SECRET_PATTERNS = (
    re.compile(r"(?<![A-Za-z0-9])(sk-(?:ant-|proj-)?|AIza|gh[pousr]_|hf_|xox[baprs]-)[A-Za-z0-9_-]{12,}"),
    re.compile(r"-----BEGIN [A-Z ]{0,64}PRIVATE KEY-----"),
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-]{16,}"),
)

# Blocks attempts by the agent or harness to inspect dev-set artifacts/ dirs.
ARTIFACT_DIR_RE = re.compile(
    r"(^|/)(dev[_-]?)?artifacts?(/|$)",
    re.IGNORECASE,
)


class SafetyViolation(ValueError):
  """Raised when a request or configuration violates Stage 2 safety rules."""


def assert_model_locked(requested_model: str, declared_model: str | None = None) -> str:
  """Ensures requests call strictly the injected `MODEL_NAME`."""
  expected = (declared_model if declared_model is not None else os.environ.get("MODEL_NAME", "")).strip()
  if not expected:
    raise SafetyViolation("MODEL_NAME is not set in the environment.")
  if requested_model != expected:
    raise SafetyViolation(
        f"Blocked call to undeclared model '{requested_model}'; Stage 2 key is locked to '{expected}'."
    )
  return expected


def sanitize_request_kwargs(kwargs: dict[str, Any], declared_model: str | None = None) -> dict[str, Any]:
  """Validates and sanitizes an OpenAI Chat Completions request payload."""
  cleaned = dict(kwargs)
  model = str(cleaned.get("model") or "")
  assert_model_locked(model, declared_model=declared_model)

  for param in FORBIDDEN_REQUEST_PARAMS:
    if param in cleaned:
      raise SafetyViolation(f"Forbidden request parameter '{param}' detected (would trigger HTTP 400).")

  extra_body = cleaned.get("extra_body")
  if isinstance(extra_body, dict):
    for param in FORBIDDEN_REQUEST_PARAMS:
      if param in extra_body:
        raise SafetyViolation(f"Forbidden extra_body parameter '{param}' detected.")

  tools = cleaned.get("tools")
  if isinstance(tools, list):
    for tool in tools:
      if not isinstance(tool, dict):
        continue
      ttype = str(tool.get("type") or "")
      if ttype != "function":
        if any(ttype.startswith(p) for p in FORBIDDEN_TOOL_PREFIXES):
          raise SafetyViolation(f"Forbidden provider-hosted tool type '{ttype}'.")
        raise SafetyViolation(f"Only function tools are permitted (got type='{ttype}').")
      bad_keys = FORBIDDEN_TOOL_KEYS.intersection(tool.keys())
      if bad_keys:
        raise SafetyViolation(f"Forbidden Gemini server tool keys: {sorted(bad_keys)}.")

  # Gemini 4 Neon / Hydrogen / Helium reject thinkingBudget; accept only effort levels.
  if "gemini" in model.lower():
    effort = cleaned.get("reasoning_effort")
    if effort is not None:
      allowed = {"minimal", "low", "medium", "high", "xhigh"}
      if "neon" in model.lower() or "hydrogen" in model.lower():
        allowed = {"low", "medium", "high", "xhigh"}
      elif "argon" in model.lower() or "carbon" in model.lower():
        allowed = {"low", "medium", "high"}
      if effort not in allowed:
        cleaned["reasoning_effort"] = "high" if "high" in allowed else "medium"
    if "temperature" in cleaned:
      # Keep API defaults safe for reasoning models.
      pass

  return cleaned


def redact_secrets(text: str, extra_secrets: tuple[str, ...] = ()) -> str:
  """Redacts known API keys, bearer tokens, and PEM markers from log output."""
  out = str(text)
  for secret in extra_secrets:
    if secret and len(secret) >= 8:
      out = out.replace(secret, "[REDACTED]")
  env_key = os.environ.get("MODEL_API_KEY", "")
  if env_key and len(env_key) >= 8:
    out = out.replace(env_key, "[REDACTED_MODEL_KEY]")
  for pattern in SECRET_PATTERNS:
    if "bearer" in pattern.pattern.lower():
      out = pattern.sub(r"\1[REDACTED]", out)
    else:
      out = pattern.sub("[REDACTED]", out)
  return out


def is_harness_artifact_path(path: str, workdir: str = "/app") -> bool:
  """Returns True if `path` looks like a host/harness artifacts/ leak path.

  Note: Task containers legitimately have `/app/artifacts` or output folders in
  some Harbor setups only during grading; this guard specifically flags relative
  `../artifacts` traversal out of workdir or `/opt/harness/artifacts`.
  """
  norm = path.replace("\\", "/")
  if norm.startswith("/opt/harness/") and ARTIFACT_DIR_RE.search(norm[len("/opt/harness"):]):
    return True
  if "../artifacts" in norm.lower() or norm.lower().startswith("artifacts/"):
    if workdir and not norm.startswith(workdir.rstrip("/") + "/"):
      return True
  return False
