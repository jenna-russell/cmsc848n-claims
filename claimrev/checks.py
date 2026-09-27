"""Safe evaluation of claim checks and claim templates over a results dict.

Checks are agent-written Python boolean expressions such as
``r['mean_a'] > r['mean_b'] and r['p'] < 0.05``. They are parsed and
whitelisted with ``ast`` before evaluation, so an agent cannot run code here.
"""

from __future__ import annotations

import ast
import string
from dataclasses import dataclass

from claimrev.schema import Results

FUNCS = {"abs": abs, "min": min, "max": max, "round": round}
NODES = (
    ast.Expression, ast.BoolOp, ast.And, ast.Or, ast.UnaryOp, ast.Not, ast.USub, ast.UAdd,
    ast.BinOp, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod, ast.FloorDiv,
    ast.Compare, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn,
    ast.Constant, ast.Subscript, ast.Name, ast.Load, ast.Call, ast.Tuple, ast.List, ast.IfExp,
)


class CheckSyntaxError(ValueError):
    pass


@dataclass(frozen=True)
class CheckResult:
    passed: bool | None
    error: str | None = None


def _validate(node: ast.AST) -> None:
    if not isinstance(node, NODES):
        raise CheckSyntaxError(f"disallowed syntax: {type(node).__name__}")
    if isinstance(node, ast.Name) and node.id not in ("r", *FUNCS):
        raise CheckSyntaxError(f"unknown name: {node.id}")
    if isinstance(node, ast.Call):
        if not (isinstance(node.func, ast.Name) and node.func.id in FUNCS) or node.keywords:
            raise CheckSyntaxError("only abs/min/max/round calls are allowed")
    if isinstance(node, ast.Subscript):
        ok = (isinstance(node.value, ast.Name) and node.value.id == "r"
              and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str))
        if not ok:
            raise CheckSyntaxError("subscripts must look like r['key']")
    for child in ast.iter_child_nodes(node):
        _validate(child)


def parse_check(expr: str) -> ast.Expression:
    tree = ast.parse(expr, mode="eval")
    _validate(tree)
    return tree


def check_keys(expr: str) -> set[str]:
    return {n.slice.value for n in ast.walk(parse_check(expr))
            if isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Constant)}


def evaluate_check(expr: str, results: Results) -> CheckResult:
    try:
        code = compile(parse_check(expr), "<check>", "eval")
        value = eval(code, {"__builtins__": {}, **FUNCS}, {"r": results})  # noqa: S307 - whitelisted AST
    except CheckSyntaxError as e:
        return CheckResult(None, f"syntax: {e}")
    except KeyError as e:
        return CheckResult(None, f"missing result key {e}")
    except Exception as e:  # arithmetic on None, division by zero, type errors
        return CheckResult(None, f"{type(e).__name__}: {e}")
    if not isinstance(value, bool):
        return CheckResult(None, f"check returned {type(value).__name__}, not bool")
    return CheckResult(value)


def template_keys(template: str) -> set[str]:
    return {field for _, field, _, _ in string.Formatter().parse(template) if field}


def render(template: str, results: Results) -> str:
    """Format a claim template; raises KeyError/ValueError if it cannot be rendered."""
    return template.format_map(results)
