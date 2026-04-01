from __future__ import annotations

import ast
import math
from typing import Any, Dict

from app.tools.base import BaseResearchTool


ALLOWED_BINOPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.Pow: lambda a, b: a**b,
    ast.Mod: lambda a, b: a % b,
}

ALLOWED_UNARYOPS = {
    ast.UAdd: lambda a: +a,
    ast.USub: lambda a: -a,
}

ALLOWED_FUNCTIONS = {
    "sqrt": math.sqrt,
    "log": math.log,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "abs": abs,
    "round": round,
}

ALLOWED_NAMES = {
    "pi": math.pi,
    "e": math.e,
}


class CalculatorTool(BaseResearchTool):
    name = "calculator"
    description = "Safely evaluate arithmetic expressions."

    def run(self, tool_input: str) -> Dict[str, Any]:
        expression = tool_input.replace("^", "**").strip()
        if not expression:
            raise ValueError("Calculator received an empty expression.")
        result = self._evaluate(expression)
        return {
            "expression": expression,
            "result": result,
        }

    def _evaluate(self, expression: str) -> Any:
        node = ast.parse(expression, mode="eval")
        return self._eval_node(node.body)

    def _eval_node(self, node: ast.AST) -> Any:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.Num):
            return node.n
        if isinstance(node, ast.BinOp) and type(node.op) in ALLOWED_BINOPS:
            left = self._eval_node(node.left)
            right = self._eval_node(node.right)
            return ALLOWED_BINOPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in ALLOWED_UNARYOPS:
            value = self._eval_node(node.operand)
            return ALLOWED_UNARYOPS[type(node.op)](value)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            function_name = node.func.id
            if function_name not in ALLOWED_FUNCTIONS:
                raise ValueError(f"Unsupported function: {function_name}")
            args = [self._eval_node(arg) for arg in node.args]
            return ALLOWED_FUNCTIONS[function_name](*args)
        if isinstance(node, ast.Name) and node.id in ALLOWED_NAMES:
            return ALLOWED_NAMES[node.id]
        raise ValueError(f"Unsupported expression component: {ast.dump(node)}")

