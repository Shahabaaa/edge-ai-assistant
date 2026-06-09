from __future__ import annotations

import argparse

from edge_assistant.app import EdgeAssistant
from edge_assistant.config import AssistantConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run an edge-ready AI assistant.")
    parser.add_argument("--model", help="TinyLLaMA model name or local path.")
    parser.add_argument("--lora", help="LoRA adapter path.")
    parser.add_argument("--memory", default="work/memory.sqlite3", help="SQLite memory path.")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--no-quantized", action="store_true")
    parser.add_argument("--speech-in", action="store_true")
    parser.add_argument("--speech-out", action="store_true")
    parser.add_argument("--once", help="Send one prompt and exit.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    assistant = EdgeAssistant(AssistantConfig.from_args(args))

    if args.once:
        print(assistant.respond(args.once))
        return

    print(f"Edge assistant ready ({assistant.backend.name}). Type 'exit' to quit.")
    while True:
        try:
            user_text = assistant.next_input()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if user_text.strip().lower() in {"exit", "quit"}:
            break
        print(f"assistant> {assistant.respond(user_text)}")


if __name__ == "__main__":
    main()
