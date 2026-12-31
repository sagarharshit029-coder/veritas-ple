# VERITAS-PLE

**Verified Engineering Reasoning with Iterative Tool-Routed Audit** — an Apache-2.0 autonomous agent harness for **Physical-Engineering's Last Exam (PLE)** targeting `google-cloud/gemini-4-neon`.

## Architecture

VERITAS-PLE addresses the four dominant failure modes on long-horizon physical engineering benchmarks: hard-constraint (`G = 0`) cliffs, 144–264+ tool MCP schema bloat, wasted high-effort reasoning on routine tool turns, and unrecovered edit/fail loops.

1. **`veritas/mcp_router.py`** — Dynamic Okapi BM25 MCP Tool Router compressing arbitrary task MCP catalogs (email, spreadsheets, OpenProject, Nextcloud, CAD) into **3 compact meta-tools**: `search_tools`, `inspect_tool`, and `call_mcp_tool`.
2. **`veritas/constraint_compiler.py`** — Compiles `constraints.json` before any file generation: Hard `G`-gates, exact deliverable manifest (with `/filesystem/filesystem/` mirror ambiguity detection), required world-state actions, and quantitative objectives `O`.
3. **`veritas/verify_gates.py`** — Deterministic verification suite executed inside the task container: Pint/SI unit validation, SymPy symbolic checks, `openpyxl`/XML zero-formula-error auditing (`#REF!`, `#DIV/0!`, `#VALUE!`, `#NAME?`, `#N/A`, `#NUM!`, `#NULL!`), IFC4 STEP/`ifcopenshell` sanity checks, ZIP integrity, and Python/JSON syntax checks.
4. **`veritas/reasoning_sandwich.py`** — Adaptive `reasoning_effort` router (`xhigh` for Planning/Constraint Compilation & Audit; `high` for Engineering Execution; `medium` for Routine Parsing/Lookups), Image-Payload Governor (`<=1600px`, `<=1.5 MB`, `<=8` attachments), Tool-Output Compactor (`<=8 KB`), and proactive context pruning.
5. **`veritas/reflex_recovery.py`** — Tracks per-file edit counts and consecutive gate/command error signatures; triggers ReflexGrad causal diagnosis + bounded file checkpoint rollback after 3 stalled loops.
6. **`veritas/pre_completion_gate.py`** — Intercepts `done` until all hard `G`-gates and deliverable checks pass (or deadline wrap-up), producing an evidence-indexed `final_message.md`.
7. **`veritas/safety.py`** — Locks all requests to the injected `MODEL_NAME` (prevents HTTP `403`), blocks forbidden provider-hosted tools & `thinkingBudget` (prevents HTTP `400`), redacts secrets from logs, and prohibits runtime access to `artifacts/`.

## Submission Compliance

- **License**: Apache-2.0 (`LICENSE`)
- **Model**: `google-cloud/gemini-4-neon` (OpenAI Chat Completions streaming with full Gemini thought-signature preservation)
- **Install**: Installs strictly under `/opt/harness/venv` via `uv venv --python 3.12 /opt/harness/venv`
- **Serve**: `serve.py` via `taskbridge.py` (`0.0.0.0:$PORT`, `ping_interval=None`, 2 CPUs / 4 GB RAM / 1 GB `/tmp`)
- **No secrets**: Contains zero API keys, zero hardcoded task answers, zero provider-hosted tools.

## Local & Cloud Verification

```bash
# Validate submission.yaml without Docker
python -m kit validate veritas_ple

# Run full Docker build + smoke + MCP + cancel checks (Linux/WSL/Cloud VM with Docker + uv)
uv run python -m kit check veritas_ple --cancel-test

# Evaluate all 29 public dev tasks and export artifacts/
uv run python eval/run.py veritas_ple --env-file local.env

# Verify artifacts/ integrity
uv run python -m kit artifacts veritas_ple
```

## License

Apache License 2.0 — see [LICENSE](LICENSE).
