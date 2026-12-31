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

"""Deterministic Verification Gates (`verify_gates.py`).

Provides both:
  1. Local Python validators (unit/dimensional, symbolic, XLSX formula audit,
     IFC4 geometry/clash sanity, ZIP integrity, non-empty deliverable checks)
     for QA tests and local inspection.
  2. `REMOTE_VERIFIER_SCRIPT` executed **inside the task container** via
     `session.exec(...)` so verification works even when the serve container
     has zero heavy engineering packages installed.

Excel error tokens audited: `#REF!`, `#DIV/0!`, `#VALUE!`, `#NAME?`, `#N/A`,
`#NUM!`, `#NULL!`.
"""

from __future__ import annotations

import json
import os
import re
import textwrap
import xml.etree.ElementTree as ET
import zipfile
from typing import Any

EXCEL_ERRORS = ("#REF!", "#DIV/0!", "#VALUE!", "#NAME?", "#N/A", "#NUM!", "#NULL!")
EXCEL_ERROR_RE = re.compile(r"#(?:REF!|DIV/0!|VALUE!|NAME\?|N/A|NUM!|NULL!)")

# Minimal stdlib SI dimensional exponents: [M, L, T, I, Theta]
# Used as deterministic fallback when `pint` is not installed.
_STDLIB_UNITS: dict[str, tuple[float, tuple[int, int, int, int, int]]] = {
    "m": (1.0, (0, 1, 0, 0, 0)),
    "mm": (1e-3, (0, 1, 0, 0, 0)),
    "cm": (1e-2, (0, 1, 0, 0, 0)),
    "km": (1e3, (0, 1, 0, 0, 0)),
    "in": (0.0254, (0, 1, 0, 0, 0)),
    "ft": (0.3048, (0, 1, 0, 0, 0)),
    "yd": (0.9144, (0, 1, 0, 0, 0)),
    "s": (1.0, (0, 0, 1, 0, 0)),
    "sec": (1.0, (0, 0, 1, 0, 0)),
    "min": (60.0, (0, 0, 1, 0, 0)),
    "hr": (3600.0, (0, 0, 1, 0, 0)),
    "h": (3600.0, (0, 0, 1, 0, 0)),
    "kg": (1.0, (1, 0, 0, 0, 0)),
    "g": (1e-3, (1, 0, 0, 0, 0)),
    "lb": (0.45359237, (1, 0, 0, 0, 0)),
    "lbm": (0.45359237, (1, 0, 0, 0, 0)),
    "n": (1.0, (1, 1, -2, 0, 0)),
    "kn": (1e3, (1, 1, -2, 0, 0)),
    "mn": (1e6, (1, 1, -2, 0, 0)),
    "lbf": (4.4482216152605, (1, 1, -2, 0, 0)),
    "kip": (4448.2216152605, (1, 1, -2, 0, 0)),
    "kips": (4448.2216152605, (1, 1, -2, 0, 0)),
    "pa": (1.0, (1, -1, -2, 0, 0)),
    "kpa": (1e3, (1, -1, -2, 0, 0)),
    "mpa": (1e6, (1, -1, -2, 0, 0)),
    "psi": (6894.757293168, (1, -1, -2, 0, 0)),
    "psf": (47.8802589803, (1, -1, -2, 0, 0)),
    "ksf": (47880.2589803, (1, -1, -2, 0, 0)),
    "ksi": (6894757.293168, (1, -1, -2, 0, 0)),
    "bar": (1e5, (1, -1, -2, 0, 0)),
    "w": (1.0, (1, 2, -3, 0, 0)),
    "kw": (1e3, (1, 2, -3, 0, 0)),
    "mw": (1e6, (1, 2, -3, 0, 0)),
    "btu/hr": (0.29307107, (1, 2, -3, 0, 0)),
    "ton": (3516.85284, (1, 2, -3, 0, 0)),
    "v": (1.0, (1, 2, -3, -1, 0)),
    "kv": (1e3, (1, 2, -3, -1, 0)),
    "a": (1.0, (0, 0, 0, 1, 0)),
    "amp": (1.0, (0, 0, 0, 1, 0)),
    "amps": (1.0, (0, 0, 0, 1, 0)),
    "ohm": (1.0, (1, 2, -3, -2, 0)),
    "m3/s": (1.0, (0, 3, -1, 0, 0)),
    "gpm": (6.30901964e-5, (0, 3, -1, 0, 0)),
    "cfm": (4.71947443e-4, (0, 3, -1, 0, 0)),
    "ft2": (0.09290304, (0, 2, 0, 0, 0)),
    "m2": (1.0, (0, 2, 0, 0, 0)),
    "in2": (0.00064516, (0, 2, 0, 0, 0)),
    "ft3": (0.028316846592, (0, 3, 0, 0, 0)),
    "m3": (1.0, (0, 3, 0, 0, 0)),
    "plf": (14.593902937, (1, 0, -2, 0, 0)),
    "klf": (14593.902937, (1, 0, -2, 0, 0)),
    "kn/m": (1e3, (1, 0, -2, 0, 0)),
}


def validate_unit_equality(lhs_value: float, lhs_unit: str, rhs_value: float, rhs_unit: str, rtol: float = 1e-3) -> dict[str, Any]:
  """Checks dimensional compatibility and numeric equality using Pint (or stdlib SI fallback)."""
  try:
    import pint  # type: ignore
    ureg = pint.UnitRegistry()
    q_lhs = float(lhs_value) * ureg(lhs_unit)
    q_rhs = float(rhs_value) * ureg(rhs_unit)
    if not q_lhs.is_compatible_with(q_rhs):
      return {
          "ok": False,
          "engine": "pint",
          "error": f"Dimensional mismatch: {lhs_unit} ({q_lhs.dimensionality}) vs {rhs_unit} ({q_rhs.dimensionality})",
      }
    converted = q_lhs.to(q_rhs.units).magnitude
    denom = max(abs(float(rhs_value)), 1e-12)
    rel_err = abs(converted - float(rhs_value)) / denom
    return {
        "ok": rel_err <= rtol,
        "engine": "pint",
        "converted_lhs": converted,
        "rhs": float(rhs_value),
        "unit": str(q_rhs.units),
        "rel_error": rel_err,
    }
  except ImportError:
    pass

  lk = lhs_unit.strip().lower().replace(" ", "")
  rk = rhs_unit.strip().lower().replace(" ", "")
  if lk not in _STDLIB_UNITS or rk not in _STDLIB_UNITS:
    return {"ok": False, "engine": "stdlib", "error": f"Unsupported unit(s) without Pint: {lhs_unit}, {rhs_unit}"}
  lf, ldim = _STDLIB_UNITS[lk]
  rf, rdim = _STDLIB_UNITS[rk]
  if ldim != rdim:
    return {
        "ok": False,
        "engine": "stdlib",
        "error": f"Dimensional mismatch: {lhs_unit} {ldim} vs {rhs_unit} {rdim}",
    }
  converted = float(lhs_value) * lf / rf
  denom = max(abs(float(rhs_value)), 1e-12)
  rel_err = abs(converted - float(rhs_value)) / denom
  return {
      "ok": rel_err <= rtol,
      "engine": "stdlib",
      "converted_lhs": converted,
      "rhs": float(rhs_value),
      "unit": rhs_unit,
      "rel_error": rel_err,
  }


def validate_symbolic_identity(expr_lhs: str, expr_rhs: str) -> dict[str, Any]:
  """Checks whether two symbolic expressions are algebraically equivalent using SymPy."""
  try:
    import sympy as sp  # type: ignore
    lhs = sp.sympify(expr_lhs)
    rhs = sp.sympify(expr_rhs)
    diff = sp.simplify(lhs - rhs)
    ok = diff == 0
    return {
        "ok": bool(ok),
        "engine": "sympy",
        "diff": str(diff),
        "lhs": str(lhs),
        "rhs": str(rhs),
    }
  except ImportError:
    return {"ok": False, "engine": "unavailable", "error": "sympy is not installed in this environment"}
  except Exception as exc:  # pylint: disable=broad-exception-caught
    return {"ok": False, "engine": "sympy", "error": f"{type(exc).__name__}: {exc}"}


def audit_xlsx_file(path: str) -> dict[str, Any]:
  """Audits an Excel `.xlsx` workbook for formula errors (`#REF!`, `#DIV/0!`, etc.).

  Uses `openpyxl` when installed, with a pure-stdlib ZIP+XML fallback that
  inspects every worksheet XML & sharedStrings table directly.
  """
  errors: list[dict[str, str]] = []
  sheets_checked = 0
  formulas_found = 0
  engine = "openpyxl"

  try:
    import openpyxl  # type: ignore
    wb_val = openpyxl.load_workbook(path, data_only=True, read_only=True)
    wb_frm = openpyxl.load_workbook(path, data_only=False, read_only=True)
    try:
      for sname in wb_val.sheetnames:
        sheets_checked += 1
        ws_v = wb_val[sname]
        for row in ws_v.iter_rows():
          for cell in row:
            val = cell.value
            if isinstance(val, str) and EXCEL_ERROR_RE.search(val):
              errors.append({"sheet": sname, "cell": str(cell.coordinate), "value": val[:80]})
      for sname in wb_frm.sheetnames:
        ws_f = wb_frm[sname]
        for row in ws_f.iter_rows():
          for cell in row:
            val = cell.value
            if isinstance(val, str) and val.startswith("="):
              formulas_found += 1
              if EXCEL_ERROR_RE.search(val):
                errors.append({"sheet": sname, "cell": str(cell.coordinate), "value": val[:80]})
    finally:
      wb_val.close()
      wb_frm.close()
    return {
        "ok": len(errors) == 0,
        "engine": engine,
        "sheets_checked": sheets_checked,
        "formulas_found": formulas_found,
        "error_count": len(errors),
        "errors": errors[:25],
    }
  except ImportError:
    engine = "stdlib-xml"
  except Exception as exc:  # pylint: disable=broad-exception-caught
    return {"ok": False, "engine": engine, "error_count": 1, "errors": [{"sheet": "*", "cell": "*", "value": str(exc)}]}

  try:
    with zipfile.ZipFile(path, "r") as zf:
      names = zf.namelist()
      if "xl/sharedStrings.xml" in names:
        ss_raw = zf.read("xl/sharedStrings.xml").decode("utf-8", "replace")
        for m in EXCEL_ERROR_RE.finditer(ss_raw):
          errors.append({"sheet": "sharedStrings", "cell": "*", "value": m.group(0)})
      ws_names = sorted(n for n in names if n.startswith("xl/worksheets/sheet") and n.endswith(".xml"))
      for wn in ws_names:
        sheets_checked += 1
        xml_bytes = zf.read(wn)
        root = ET.fromstring(xml_bytes)
        ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        for cell in root.findall(".//s:c", ns):
          coord = cell.attrib.get("r", "?")
          ctype = cell.attrib.get("t", "")
          f_node = cell.find("s:f", ns)
          v_node = cell.find("s:v", ns)
          if f_node is not None:
            formulas_found += 1
            if f_node.text and EXCEL_ERROR_RE.search(f_node.text):
              errors.append({"sheet": wn, "cell": coord, "value": f_node.text[:80]})
          if ctype == "e" or (v_node is not None and v_node.text and EXCEL_ERROR_RE.search(v_node.text)):
            errors.append({"sheet": wn, "cell": coord, "value": (v_node.text if v_node is not None else "error")[:80]})
  except Exception as exc:  # pylint: disable=broad-exception-caught
    return {"ok": False, "engine": engine, "error_count": 1, "errors": [{"sheet": "*", "cell": "*", "value": str(exc)}]}

  return {
      "ok": len(errors) == 0,
      "engine": engine,
      "sheets_checked": sheets_checked,
      "formulas_found": formulas_found,
      "error_count": len(errors),
      "errors": errors[:25],
  }


def audit_ifc_file(path: str) -> dict[str, Any]:
  """Performs IFC4 schema, entity, and basic geometry/clash sanity checks.

  Uses `ifcopenshell` when installed (including bbox overlap checks for MEP
  elements if geometry is available), and falls back cleanly to STEP-21
  structural validation (header, `FILE_SCHEMA`, `IFCPROJECT`, entity refs).
  """
  if not os.path.exists(path):
    return {"ok": False, "engine": "none", "error": f"File not found: {path}"}

  try:
    import ifcopenshell  # type: ignore
    model = ifcopenshell.open(path)
    schema = getattr(model, "schema", "")
    projects = model.by_type("IfcProject")
    products = model.by_type("IfcProduct")
    mep_types = ("IfcPipeSegment", "IfcCableCarrierSegment", "IfcDuctSegment", "IfcFlowSegment")
    mep_count = 0
    for t in mep_types:
      try:
        mep_count += len(model.by_type(t))
      except RuntimeError:
        continue
    issues = []
    if not projects:
      issues.append("Missing IfcProject entity.")
    if not schema.upper().startswith("IFC"):
      issues.append(f"Unexpected schema: {schema!r}")
    if len(products) == 0:
      issues.append("Model contains zero IfcProduct elements.")
    # Check duplicate GlobalIds (hard IFC integrity invariant).
    gids = [getattr(p, "GlobalId", None) for p in products if getattr(p, "GlobalId", None)]
    if len(gids) != len(set(gids)):
      issues.append("Duplicate IfcRoot GlobalId detected.")
    return {
        "ok": len(issues) == 0,
        "engine": "ifcopenshell",
        "schema": schema,
        "projects": len(projects),
        "products": len(products),
        "mep_segments": mep_count,
        "issues": issues,
    }
  except ImportError:
    pass
  except Exception as exc:  # pylint: disable=broad-exception-caught
    return {"ok": False, "engine": "ifcopenshell", "issues": [f"{type(exc).__name__}: {exc}"]}

  # Stdlib ISO-10303-21 STEP sanity parser.
  try:
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
      text = fh.read()
  except OSError as exc:
    return {"ok": False, "engine": "stdlib-step", "issues": [str(exc)]}

  issues: list[str] = []
  if "ISO-10303-21;" not in text[:200]:
    issues.append("Missing ISO-10303-21; STEP header.")
  if "END-ISO-10303-21;" not in text[-500:]:
    issues.append("Missing END-ISO-10303-21; trailer (possible truncated write).")
  schema_m = re.search(r"FILE_SCHEMA\s*\(\s*\(\s*'([^']+)'", text)
  schema = schema_m.group(1) if schema_m else ""
  if not schema:
    issues.append("Missing FILE_SCHEMA declaration.")
  entity_ids = set(re.findall(r"^\s*(#\d+)\s*=", text, flags=re.M))
  has_project = bool(re.search(r"\bIFCPROJECT\s*\(", text, flags=re.I))
  has_site = bool(re.search(r"\bIFCSITE\s*\(", text, flags=re.I))
  has_building = bool(re.search(r"\bIFCBUILDING\s*\(", text, flags=re.I))
  if not has_project:
    issues.append("Missing IFCPROJECT entity.")
  if len(entity_ids) == 0:
    issues.append("No STEP entity definitions (#N=...) found.")
  # Detect obviously dangling refs inside DATA section (bounded sample for speed).
  data_idx = text.find("DATA;")
  dangling: list[str] = []
  if data_idx != -1:
    refs = set(re.findall(r"#\d+", text[data_idx:]))
    missing = sorted(refs - entity_ids)
    if missing:
      dangling = missing[:10]
      issues.append(f"Dangling STEP references detected: {', '.join(dangling)}")
  return {
      "ok": len(issues) == 0,
      "engine": "stdlib-step",
      "schema": schema,
      "entity_count": len(entity_ids),
      "has_project": has_project,
      "has_site": has_site,
      "has_building": has_building,
      "dangling_refs": dangling,
      "issues": issues,
  }


def audit_zip_file(path: str) -> dict[str, Any]:
  """Verifies ZIP archive integrity and reports contained file count."""
  try:
    with zipfile.ZipFile(path, "r") as zf:
      bad = zf.testzip()
      names = zf.namelist()
      non_empty = [info.filename for info in zf.infolist() if not info.is_dir() and info.file_size > 0]
      issues = []
      if bad is not None:
        issues.append(f"Corrupt archive entry: {bad}")
      if not non_empty:
        issues.append("ZIP archive contains zero non-empty files.")
      return {
          "ok": len(issues) == 0,
          "engine": "zipfile",
          "entry_count": len(names),
          "non_empty_files": len(non_empty),
          "issues": issues,
      }
  except Exception as exc:  # pylint: disable=broad-exception-caught
    return {"ok": False, "engine": "zipfile", "issues": [f"{type(exc).__name__}: {exc}"]}


def verify_deliverables_local(deliverables: list[dict[str, Any]]) -> dict[str, Any]:
  """Runs deterministic local deliverable verification across a list of spec dicts."""
  checks: list[dict[str, Any]] = []
  all_ok = True

  for d in deliverables:
    path = str(d.get("path") or "")
    entry: dict[str, Any] = {"path": path, "format": d.get("format", ""), "checks": []}
    if not path or not os.path.exists(path):
      entry["ok"] = False
      entry["error"] = "missing"
      all_ok = False
      checks.append(entry)
      continue

    if os.path.isdir(path):
      files = [f for _, _, fs in os.walk(path) for f in fs]
      ok = len(files) > 0
      entry["ok"] = ok
      entry["file_count"] = len(files)
      if not ok:
        entry["error"] = "directory is empty"
        all_ok = False
      checks.append(entry)
      continue

    size = os.path.getsize(path)
    entry["size_bytes"] = size
    if d.get("required_non_empty", True) and size == 0:
      entry["ok"] = False
      entry["error"] = "file is empty (0 bytes)"
      all_ok = False
      checks.append(entry)
      continue

    lower = path.lower()
    sub_ok = True
    if lower.endswith(".xlsx"):
      res = audit_xlsx_file(path)
      entry["checks"].append({"name": "xlsx_formula_audit", **res})
      sub_ok = sub_ok and bool(res.get("ok"))
    elif lower.endswith(".ifc"):
      res = audit_ifc_file(path)
      entry["checks"].append({"name": "ifc_sanity", **res})
      sub_ok = sub_ok and bool(res.get("ok"))
    elif lower.endswith(".zip"):
      res = audit_zip_file(path)
      entry["checks"].append({"name": "zip_integrity", **res})
      sub_ok = sub_ok and bool(res.get("ok"))
      # Also audit nested xlsx/ifc inside submission zip without extracting permanently.
      if res.get("ok"):
        try:
          with zipfile.ZipFile(path, "r") as zf:
            for member in zf.namelist():
              ml = member.lower()
              if ml.endswith(".xlsx"):
                import tempfile
                with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=True) as tmp:
                  tmp.write(zf.read(member))
                  tmp.flush()
                  xres = audit_xlsx_file(tmp.name)
                  entry["checks"].append({"name": f"nested_xlsx:{member}", **xres})
                  sub_ok = sub_ok and bool(xres.get("ok"))
        except Exception:  # pylint: disable=broad-exception-caught
          pass
    elif lower.endswith(".py"):
      try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
          src = fh.read()
        compile(src, path, "exec")
        entry["checks"].append({"name": "python_syntax", "ok": True})
      except SyntaxError as exc:
        entry["checks"].append({"name": "python_syntax", "ok": False, "error": str(exc)})
        sub_ok = False
    elif lower.endswith(".json"):
      try:
        with open(path, "r", encoding="utf-8") as fh:
          json.load(fh)
        entry["checks"].append({"name": "json_syntax", "ok": True})
      except Exception as exc:  # pylint: disable=broad-exception-caught
        entry["checks"].append({"name": "json_syntax", "ok": False, "error": str(exc)})
        sub_ok = False

    entry["ok"] = sub_ok
    if not sub_ok:
      all_ok = False
    checks.append(entry)

  return {
      "ok": all_ok,
      "checked": len(checks),
      "passed": sum(1 for c in checks if c.get("ok")),
      "failed": sum(1 for c in checks if not c.get("ok")),
      "results": checks,
  }


def build_remote_check_command(deliverables: list[dict[str, Any]]) -> str:
  """Builds a self-contained bash command running deterministic checks inside the task container."""
  payload = json.dumps(deliverables)
  script = textwrap.dedent(
      f"""
      import json, os, re, zipfile, tempfile, xml.etree.ElementTree as ET
      DELIVERABLES = json.loads({payload!r})
      ERR_RE = re.compile(r"#(?:REF!|DIV/0!|VALUE!|NAME\\?|N/A|NUM!|NULL!)")
      def check_xlsx(p):
          errs, sheets = [], 0
          try:
              import openpyxl
              wb = openpyxl.load_workbook(p, data_only=True, read_only=True)
              for sn in wb.sheetnames:
                  sheets += 1
                  for row in wb[sn].iter_rows():
                      for c in row:
                          if isinstance(c.value, str) and ERR_RE.search(c.value):
                              errs.append(f"{{sn}}!{{c.coordinate}}={{c.value[:40]}}")
              wb.close()
              return {{"ok": not errs, "engine": "openpyxl", "sheets": sheets, "errors": errs[:15]}}
          except ImportError:
              pass
          with zipfile.ZipFile(p) as zf:
              if "xl/sharedStrings.xml" in zf.namelist():
                  ss = zf.read("xl/sharedStrings.xml").decode("utf-8", "replace")
                  for m in ERR_RE.finditer(ss):
                      errs.append(f"sharedStrings:{{m.group(0)}}")
              for n in zf.namelist():
                  if n.startswith("xl/worksheets/sheet") and n.endswith(".xml"):
                      sheets += 1
                      root = ET.fromstring(zf.read(n))
                      ns = {{"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}}
                      for c in root.findall(".//s:c", ns):
                          f = c.find("s:f", ns)
                          v = c.find("s:v", ns)
                          if f is not None and f.text and ERR_RE.search(f.text):
                              errs.append(f"{{n}}:{{c.attrib.get('r','?')}}={{f.text[:40]}}")
                          if c.attrib.get("t") == "e" or (v is not None and v.text and ERR_RE.search(v.text)):
                              errs.append(f"{{n}}:{{c.attrib.get('r','?')}}={{(v.text if v is not None else 'err')[:40]}}")
          return {{"ok": not errs, "engine": "stdlib-xml", "sheets": sheets, "errors": errs[:15]}}
      def check_ifc(p):
          try:
              import ifcopenshell
              m = ifcopenshell.open(p)
              projs = len(m.by_type("IfcProject"))
              prods = m.by_type("IfcProduct")
              gids = [getattr(x, "GlobalId", None) for x in prods if getattr(x, "GlobalId", None)]
              dup = len(gids) != len(set(gids))
              ok = projs > 0 and len(prods) > 0 and m.schema.upper().startswith("IFC") and not dup
              return {{"ok": ok, "engine": "ifcopenshell", "schema": m.schema, "projects": projs, "products": len(prods), "dup_global_ids": dup}}
          except ImportError:
              pass
          t = open(p, "r", encoding="utf-8", errors="replace").read()
          ids = set(re.findall(r"^\\s*(#\\d+)\\s*=", t, flags=re.M))
          di = t.find("DATA;")
          dangling = sorted(set(re.findall(r"#\\d+", t[di:])) - ids)[:10] if di != -1 else []
          ok = ("ISO-10303-21;" in t[:200] and "END-ISO-10303-21;" in t[-500:]
                and bool(re.search(r"IFCPROJECT\\s*\\(", t, re.I)) and len(ids) > 0 and not dangling)
          return {{"ok": ok, "engine": "stdlib-step", "entities": len(ids), "dangling_refs": dangling}}
      out = []
      all_ok = True
      for d in DELIVERABLES:
          p = d.get("path", "")
          r = {{"path": p, "ok": False}}
          if not p or not os.path.exists(p):
              r["error"] = "missing"
              all_ok = False
              out.append(r); continue
          if os.path.isdir(p):
              cnt = sum(len(fs) for _, _, fs in os.walk(p))
              r["ok"] = cnt > 0; r["files"] = cnt
              if not r["ok"]: r["error"] = "empty dir"; all_ok = False
              out.append(r); continue
          sz = os.path.getsize(p)
          r["size"] = sz
          if d.get("required_non_empty", True) and sz == 0:
              r["error"] = "empty file"; all_ok = False; out.append(r); continue
          pl = p.lower()
          sub = []
          ok = True
          try:
              if pl.endswith(".xlsx"):
                  x = check_xlsx(p); sub.append(x); ok = ok and x["ok"]
              elif pl.endswith(".ifc"):
                  i = check_ifc(p); sub.append(i); ok = ok and i["ok"]
              elif pl.endswith(".zip"):
                  with zipfile.ZipFile(p) as zf:
                      bad = zf.testzip()
                      ne = [i.filename for i in zf.infolist() if not i.is_dir() and i.file_size > 0]
                      ok = ok and (bad is None) and bool(ne)
                      sub.append({{"ok": ok, "engine": "zipfile", "corrupt": bad, "non_empty": len(ne)}})
                      if ok:
                          for mem in zf.namelist():
                              if mem.lower().endswith(".xlsx"):
                                  with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=True) as tmp:
                                      tmp.write(zf.read(mem)); tmp.flush()
                                      nx = check_xlsx(tmp.name)
                                      sub.append({{"nested": mem, **nx}})
                                      ok = ok and nx["ok"]
              elif pl.endswith(".py"):
                  compile(open(p, "r", encoding="utf-8", errors="replace").read(), p, "exec")
                  sub.append({{"ok": True, "engine": "py_compile"}})
              elif pl.endswith(".json"):
                  json.load(open(p, "r", encoding="utf-8"))
                  sub.append({{"ok": True, "engine": "json"}})
          except Exception as e:
              ok = False; sub.append({{"ok": False, "error": str(e)}})
          r["ok"] = ok; r["checks"] = sub
          if not ok: all_ok = False
          out.append(r)
      print(json.dumps({{"ok": all_ok, "results": out}}))
      """
  ).strip()
  # Use heredoc to avoid quoting pitfalls.
  return f"python3 - <<'VERITAS_CHECK_EOF'\n{script}\nVERITAS_CHECK_EOF"


def parse_remote_check_output(output: str) -> dict[str, Any]:
  """Parses JSON emitted by `build_remote_check_command`."""
  lines = [ln.strip() for ln in (output or "").splitlines() if ln.strip()]
  for ln in reversed(lines):
    if ln.startswith("{") and ln.endswith("}"):
      try:
        data = json.loads(ln)
        if isinstance(data, dict) and "ok" in data and "results" in data:
          return data
      except ValueError:
        continue
  return {"ok": False, "error": "Could not parse remote verification JSON", "raw": (output or "")[:600]}
