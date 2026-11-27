"""Interactive CLI:  python main.py [--data data]"""
import argparse

from agent import RAGAgent
from rag import Retriever
from tools import ToolBox


def main():
    ap = argparse.ArgumentParser(description="Agent-Based RAG System")
    ap.add_argument("--data", default="data", help="folder with .txt/.md/.pdf files")
    ap.add_argument("--quiet", action="store_true", help="hide tool-call trace")
    args = ap.parse_args()

    retriever = Retriever(args.data)
    print(f"Indexed {len(retriever.chunks)} chunks from: {', '.join(retriever.sources())}")
    agent = RAGAgent(ToolBox(retriever), verbose=not args.quiet)

    print("Ask a question (type 'exit' to quit).\n")
    while True:
        q = input("You: ").strip()
        if q.lower() in {"exit", "quit", ""}:
            break
        print(f"\nAgent: {agent.ask(q)}\n")


if __name__ == "__main__":
    main()
