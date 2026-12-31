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

"""Public harness module re-exporting VERITAS-PLE components for Kaggle contract."""

from __future__ import annotations

from veritas.constraint_compiler import (
    build_compiler_prompt,
    heuristic_extract_constraints,
    parse_or_fallback_constraints,
)
from veritas.engine import CORE_TOOLS, solve
from veritas.mcp_router import BM25MCPRouter, META_TOOLS
from veritas.pre_completion_gate import PreCompletionGate
from veritas.reasoning_sandwich import (
    ImagePayloadGovernor,
    ReasoningSandwich,
    compact_tool_output,
)
from veritas.reflex_recovery import ReflexRecovery
from veritas.safety import assert_model_locked, redact_secrets, sanitize_request_kwargs
from veritas.verify_gates import (
    audit_ifc_file,
    audit_xlsx_file,
    audit_zip_file,
    validate_symbolic_identity,
    validate_unit_equality,
    verify_deliverables_local,
)

__all__ = [
    "BM25MCPRouter",
    "CORE_TOOLS",
    "ImagePayloadGovernor",
    "META_TOOLS",
    "PreCompletionGate",
    "ReasoningSandwich",
    "ReflexRecovery",
    "assert_model_locked",
    "audit_ifc_file",
    "audit_xlsx_file",
    "audit_zip_file",
    "build_compiler_prompt",
    "compact_tool_output",
    "heuristic_extract_constraints",
    "parse_or_fallback_constraints",
    "redact_secrets",
    "sanitize_request_kwargs",
    "solve",
    "validate_symbolic_identity",
    "validate_unit_equality",
    "verify_deliverables_local",
]
