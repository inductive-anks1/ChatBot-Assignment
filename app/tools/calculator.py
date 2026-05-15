import ast
import math
from langchain_core.tools import tool


@tool
def calculate(expression: str) -> str:
    """Evaluate a mathematical expression. Example: '2 + 2', 'sqrt(16)', '100 * 1.18'."""
    try:
        allowed_names = {k: v for k, v in math.__dict__.items() if not k.startswith("_")}
        tree = ast.parse(expression, mode="eval")
        result = eval(compile(tree, "<string>", "eval"), {"__builtins__": {}}, allowed_names)
        return str(result)
    except Exception as e:
        return f"Error evaluating expression: {e}"
