"""The agent loop: Claude decides which tools to call until it can answer."""
import os

import anthropic

from tools import TOOL_SCHEMAS, ToolBox

MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-4-6")
MAX_STEPS = 6

SYSTEM_PROMPT = """You are a research assistant answering questions from a private knowledge base.
Rules:
- Use search_documents before answering any factual question. For multi-part questions,
  search separately for each part and rewrite the query if results are weak.
- Use calculator for any arithmetic.
- Answer ONLY from retrieved passages. If they don't contain the answer, say so.
- Cite sources inline like [filename.md]."""


class RAGAgent:
    def __init__(self, toolbox: ToolBox, verbose: bool = True):
        self.client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
        self.toolbox = toolbox
        self.verbose = verbose
        self.history: list[dict] = []

    def ask(self, question: str) -> str:
        self.history.append({"role": "user", "content": question})

        for _ in range(MAX_STEPS):
            resp = self.client.messages.create(
                model=MODEL, max_tokens=1500, system=SYSTEM_PROMPT,
                tools=TOOL_SCHEMAS, messages=self.history,
            )
            self.history.append({"role": "assistant", "content": resp.content})

            if resp.stop_reason != "tool_use":
                return "".join(b.text for b in resp.content if b.type == "text")

            results = []
            for block in resp.content:
                if block.type == "tool_use":
                    if self.verbose:
                        print(f"  🔧 {block.name}({block.input})")
                    out = self.toolbox.run(block.name, block.input)
                    results.append({"type": "tool_result", "tool_use_id": block.id, "content": out})
            self.history.append({"role": "user", "content": results})

        return "I couldn't finish within the step limit. Try a more specific question."
