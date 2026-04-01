from __future__ import annotations

import pytest

from app.tools.calculator import CalculatorTool


def test_calculator_evaluates_safe_expression() -> None:
    tool = CalculatorTool()
    result = tool.run("sqrt(16) + 2^3")
    assert result["result"] == 12.0


def test_calculator_rejects_unsafe_expression() -> None:
    tool = CalculatorTool()
    with pytest.raises(ValueError):
        tool.run("__import__('os').system('dir')")

