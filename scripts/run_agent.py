"""
Run Agent Script.
Command line interface to test the @SpotifyCares AI Support Agent
on individual customer queries with valid structured JSON output.
"""
import argparse
import json
import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agent import SpotifySupportAgent


def main():
    parser = argparse.ArgumentParser(description="Run the SpotifyCares AI Support Agent on a customer query.")
    parser.add_argument("--query", "-q", type=str, help="Customer message to process")
    parser.add_argument("--json", action="store_true", default=True, help="Output formatted JSON (default)")
    parser.add_argument("--interactive", "-i", action="store_true", help="Launch interactive CLI")

    args = parser.parse_args()
    agent = SpotifySupportAgent()

    if args.interactive or not args.query:
        print("\n========================================================")
        print("  @SpotifyCares AI Support Agent - Interactive Session  ")
        print("  (Type 'exit' or 'quit' to quit)                        ")
        print("========================================================\n")
        while True:
            try:
                user_msg = input("\nCustomer Tweet > ").strip()
                if not user_msg or user_msg.lower() in ("exit", "quit"):
                    break
                pred = agent(user_msg)
                print("\nAgent Output (JSON):")
                print(json.dumps(pred, indent=2))
            except (KeyboardInterrupt, EOFError):
                break
        print("\nExiting session.")
        return

    # Single query mode
    pred = agent(args.query)
    print(json.dumps(pred, indent=2))


if __name__ == "__main__":
    main()
