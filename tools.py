"""Tools the agent can call + their JSON schemas."""
import ast
import operator as op

from rag import Retriever

_OPS = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv,
        ast.Pow: op.pow, ast.USub: op.neg, ast.Mod: op.mod}


def _eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("Unsupported expression")


TOOL_SCHEMAS = [
    {
        "name": "search_documents",
        "description": "Search the knowledge base and return the most relevant passages "
                       "with their source file. Call it multiple times with different "
                       "queries for multi-part questions.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "A focused search query"},
                "top_k": {"type": "integer", "description": "Passages to return (default 4)"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "list_documents",
        "description": "List the documents available in the knowledge base.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "calculator",
        "description": "Evaluate an arithmetic expression, e.g. '(120 * 3) / 7'.",
        "input_schema": {
            "type": "object",
            "properties": {"expression": {"type": "string"}},
            "required": ["expression"],
        },
    },
]


class ToolBox:
    def __init__(self, retriever: Retriever):
        self.retriever = retriever

    def run(self, name: str, args: dict) -> str:
        try:
            if name == "search_documents":
                hits = self.retriever.search(args["query"], int(args.get("top_k", 4)))
                if not hits:
                    return "No relevant passages found."
                return "\n\n".join(
                    f"[{c.source} #{c.idx}] (score {s:.2f})\n{c.text}" for c, s in hits)
            if name == "list_documents":
                return "\n".join(self.retriever.sources())
            if name == "calculator":
                return str(_eval(ast.parse(args["expression"], mode="eval").body))
            return f"Unknown tool: {name}"
        except Exception as e:  # return errors to the model so it can recover
            return f"Tool error: {e}"
