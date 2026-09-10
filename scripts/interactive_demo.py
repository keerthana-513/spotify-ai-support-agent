"""
Interactive CLI for testing the @SpotifyCares AI Support Agent.
Run queries live, see intent classification, escalation decisions, and grounded replies.
"""
import sys
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt

from src.agent import SpotifySupportAgent
from src.config import EscalationAction

console = Console()


SAMPLE_QUERIES = [
    "I was charged $9.99 twice this month for Spotify Premium on my credit card. Can I get a refund?",
    "The desktop app keeps crashing every time I try to download my offline songs on Windows 11.",
    "Someone logged into my account from Russia and changed my email! I'm completely locked out!",
    "Why are all Taylor Swift songs greyed out in my playlist suddenly?",
    "My Spotify won't connect to my car's Bluetooth after the latest phone update.",
    "I love the new Discover Weekly playlist, great job team! Keep it up!",
    "Thanks for deleting 5 years of my saved music, what a fantastic service :) :)",
]


def run_demo():
    console.print("\n[bold green]===========================================================[/bold green]")
    console.print("[bold green]        @SpotifyCares AI Support Agent - Interactive Demo   [/bold green]")
    console.print("[bold green]===========================================================[/bold green]\n")
    console.print("Loading models and knowledge base...")

    agent = SpotifySupportAgent()

    console.print("[green]Ready! Type your query, or enter a number 1-7 for a sample query, or 'q' to quit.[/green]\n")

    for idx, sample in enumerate(SAMPLE_QUERIES, 1):
        console.print(f"[dim]{idx}. {sample}[/dim]")
    console.print("")

    while True:
        try:
            user_input = Prompt.ask("[bold cyan]Customer Tweet[/bold cyan]")
            if not user_input.strip():
                continue
            if user_input.strip().lower() in ["q", "quit", "exit"]:
                console.print("[yellow]Exiting demo. Goodbye![/yellow]")
                break

            # Handle sample index selection
            if user_input.strip().isdigit():
                choice = int(user_input.strip())
                if 1 <= choice <= len(SAMPLE_QUERIES):
                    query_text = SAMPLE_QUERIES[choice - 1]
                    console.print(f"[cyan]Selected:[/cyan] {query_text}")
                else:
                    console.print("[red]Invalid sample number.[/red]")
                    continue
            else:
                query_text = user_input.strip()

            prediction = agent.process_query(query_text)

            # Format result panel
            action_color = "red" if prediction.escalation_action == EscalationAction.ESCALATE else "green"

            content = (
                f"[bold]Predicted Intent:[/bold] {prediction.predicted_intent.value} "
                f"(Confidence: {prediction.intent_confidence:.2f})\n"
                f"[bold]Escalation Action:[/bold] [{action_color}]{prediction.escalation_action.value}[/{action_color}] "
                f"(Confidence: {prediction.escalation_confidence:.2f})\n"
                f"[bold]Stated Policy Reason:[/bold] {prediction.escalation_reason.value}\n"
                f"[bold]Triggered Safety Flags:[/bold] {', '.join(prediction.detected_flags) if prediction.detected_flags else 'None'}\n\n"
                f"[bold yellow]Drafted SpotifyCares Reply:[/bold yellow]\n{prediction.drafted_reply}"
            )

            console.print(Panel(content, title=f"Agent Decision [Query ID: {prediction.query_id}]", border_style="cyan"))
            console.print("")

        except (KeyboardInterrupt, EOFError):
            console.print("\n[yellow]Exiting demo. Goodbye![/yellow]")
            break


if __name__ == "__main__":
    run_demo()
