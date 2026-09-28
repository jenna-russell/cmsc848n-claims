"""'No named outputs' setting: the reviser gets the analysis script without its named export.

The frozen analysis.py is rewritten at the AST level: every string literal, attribute, variable or parameter name
equal to a results.json key becomes an opaque id (k01, k02, ...), and the "results.json" path becomes /dev/null, so the script still runs and
computes everything but exports nothing and names nothing. Comments are dropped by the round trip through the
AST (they often repeat key names). A transformed script is used only if it runs on the original inputs and
writes no results.json.
"""

from __future__ import annotations

import ast
import json
import shutil
from pathlib import Path

from pydantic import BaseModel

from claimrev.sandbox import Sandbox, fresh_copy

EXPORT = "results.json"


class NoExport(BaseModel):
    ok: bool
    renamed: int
    kept: list[str] = []
    """Keys left unrenamed because they collide with external names (generic words, keyword arguments)."""
    reason: str = ""


class _Rewrite(ast.NodeTransformer):
    def __init__(self, mapping: dict[str, str]) -> None:
        self.mapping = mapping
        self.renamed = 0

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        self.generic_visit(node)
        if node.attr in self.mapping:  # e.g. df.income_over_50k_share for a column created from a key literal
            node.attr = self.mapping[node.attr]
        return node

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if node.id in self.mapping:  # variables named after keys would leak the same semantics
            node.id = self.mapping[node.id]
        return node

    def visit_arg(self, node: ast.arg) -> ast.AST:
        if node.arg in self.mapping:
            node.arg = self.mapping[node.arg]
        return node

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        if isinstance(node.value, str):
            if node.value in self.mapping:
                self.renamed += 1
                return ast.copy_location(ast.Constant(self.mapping[node.value]), node)
            if node.value == EXPORT or node.value.endswith("/" + EXPORT):
                return ast.copy_location(ast.Constant("/dev/null"), node)
        return node


def rewrite(source: str, keys: list[str], keep: set[str] = frozenset()) -> tuple[str, int]:
    mapping = {k: f"k{i:02d}" for i, k in enumerate(sorted(keys), start=1) if k not in keep}
    t = _Rewrite(mapping)
    tree = t.visit(ast.parse(source))
    return ast.unparse(ast.fix_missing_locations(tree)) + "\n", t.renamed


def _collision_prone(source: str, keys: list[str]) -> set[str]:
    """Keys that may also be external names: single generic words, keyword-argument names, or imported names
    (e.g. a key 'f1_score' next to `from sklearn.metrics import f1_score`)."""
    tree = ast.parse(source)
    external = {kw.arg for kw in ast.walk(tree) if isinstance(kw, ast.keyword) and kw.arg}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            external |= {(a.asname or a.name).split(".")[0] for a in node.names}
    return {k for k in keys if "_" not in k or k in external}


def build_noexport(frozen: Path, inputs: list[Path], sandbox: Sandbox, scratch: Path) -> NoExport:
    """Write frozen/analysis_noexport.py and frozen/noexport.json; verify the script runs and exports nothing.
    First renames every key; if the script then fails, retries leaving collision-prone keys unrenamed."""
    results = json.loads((frozen / "results.json").read_text())
    original = (frozen / "analysis.py").read_text()
    target = frozen / "analysis_noexport.py"
    status = NoExport(ok=False, renamed=0, reason="not attempted")
    for keep in (set(), _collision_prone(original, list(results))):
        source, renamed = rewrite(original, list(results), keep)
        target.write_text(source)
        dest = fresh_copy({**{f.name: f for f in inputs}, "analysis.py": target}, scratch)
        run = sandbox.run_script(dest)
        if not run.ok:
            status = NoExport(ok=False, renamed=renamed, kept=sorted(keep), reason=f"transformed script fails: {run.stderr[-300:]}")
        elif (dest / EXPORT).exists():
            status = NoExport(ok=False, renamed=renamed, kept=sorted(keep), reason="transformed script still writes results.json")
        else:
            status = NoExport(ok=True, renamed=renamed, kept=sorted(keep))
            break
    (frozen / "noexport.json").write_text(status.model_dump_json(indent=2))
    shutil.rmtree(scratch, ignore_errors=True)
    return status
