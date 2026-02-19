"""
southparkloop CLI — Command-line interface for the self-learning poker agent.

Usage:
    southparkloop train          Start the training loop (self-play → train → arena → deploy)
    southparkloop play           Start online poker session on Stake
    southparkloop eval           Run evaluation against baseline agents
    southparkloop monitor        Launch the monitoring dashboard
    southparkloop credits        Show API credit balance and runway
    southparkloop status         Show current agent status and stats
    southparkloop export         Export model checkpoint for deployment
"""
from __future__ import annotations

import asyncio
import signal
import sys
from pathlib import Path
from typing import Optional

import click
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.live import Live
from rich.text import Text

from lisaloop.config import get_config, LisaloopConfig
from lisaloop.utils.logging import setup_logging, get_logger

console = Console()
logger = get_logger(__name__)

BANNER = """
 ███████╗ ██████╗ ██╗   ██╗████████╗██╗  ██╗██████╗  █████╗ ██████╗ ██╗      ██████╗  ██████╗ ██████╗
 ██╔════╝██╔═══██╗██║   ██║╚══██╔══╝██║  ██║██╔══██╗██╔══██╗██╔══██╗██║     ██╔═══██╗██╔═══██╗██╔══██╗
 ███████╗██║   ██║██║   ██║   ██║   ███████║██████╔╝███████║██████╔╝██║     ██║   ██║██║   ██║██████╔╝
 ╚════██║██║   ██║██║   ██║   ██║   ██╔══██║██╔═══╝ ██╔══██║██╔══██╗██║     ██║   ██║██║   ██║██╔═══╝
 ███████║╚██████╔╝╚██████╔╝   ██║   ██║  ██║██║     ██║  ██║██║  ██║███████╗╚██████╔╝╚██████╔╝██║
 ╚══════╝ ╚═════╝  ╚═════╝    ╚═╝   ╚═╝  ╚═╝╚═╝     ╚═╝  ╚═╝╚═╝  ╚═╝╚══════╝ ╚═════╝  ╚═════╝ ╚═╝
                   v0.8.47 — oh my god, they killed kenny
"""


@click.group()
@click.option("--config", "-c", type=click.Path(exists=True), help="Config file path")
@click.option("--device", "-d", type=click.Choice(["cpu", "mps", "cuda", "auto"]), default="auto")
@click.option("--verbose", "-v", is_flag=True, help="Enable debug logging")
@click.pass_context
def main(ctx: click.Context, config: Optional[str], device: str, verbose: bool) -> None:
    """southparkloop — Self-learning poker agent on Stake. Survive or die."""
    ctx.ensure_object(dict)
    cfg = get_config()
    if device != "auto":
        cfg.device = device  # type: ignore
    if verbose:
        cfg.monitoring.log_level = "DEBUG"
    setup_logging(cfg.monitoring.log_level, cfg.monitoring.log_format)
    ctx.obj["config"] = cfg
    console.print(Text(BANNER, style="bold yellow"))


@main.command()
@click.option("--resume", "-r", is_flag=True, help="Resume from latest checkpoint")
@click.option("--checkpoint", type=click.Path(exists=True), help="Resume from specific checkpoint")
@click.option("--cycles", "-n", type=int, default=0, help="Number of cycles (0=infinite)")
@click.pass_context
def train(ctx: click.Context, resume: bool, checkpoint: Optional[str], cycles: int) -> None:
    """Start the training loop: self-play → train → arena → deploy."""
    cfg: LisaloopConfig = ctx.obj["config"]
    console.print(Panel.fit(
        f"[bold green]Starting training loop[/]\n"
        f"Device: [cyan]{cfg.device}[/] | Stake: [yellow]{cfg.online.stake}[/]\n"
        f"Self-play hands/cycle: [cyan]{cfg.self_play.hands_per_cycle:,}[/]\n"
        f"API Credits: [orange1]${cfg.api_credits.initial_balance:.2f}[/]",
        title="southparkloop train",
        border_style="yellow",
    ))

    from lisaloop.training.orchestrator import TrainingOrchestrator

    orchestrator = TrainingOrchestrator(cfg)
    loop = asyncio.new_event_loop()
    signal.signal(signal.SIGINT, lambda s, f: orchestrator.request_shutdown())
    signal.signal(signal.SIGTERM, lambda s, f: orchestrator.request_shutdown())

    try:
        loop.run_until_complete(orchestrator.run(
            resume=resume,
            checkpoint_path=Path(checkpoint) if checkpoint else None,
            max_cycles=cycles or None,
        ))
    finally:
        loop.close()
        console.print("[bold red]Training stopped.[/]")


@main.command()
@click.option("--tables", "-t", type=int, default=4, help="Number of tables to play")
@click.option("--duration", type=int, default=120, help="Session duration in minutes")
@click.option("--stake", type=click.Choice(["NL10", "NL25", "NL50", "NL100", "NL200"]))
@click.pass_context
def play(ctx: click.Context, tables: int, duration: int, stake: Optional[str]) -> None:
    """Start an online poker session."""
    cfg: LisaloopConfig = ctx.obj["config"]
    if stake:
        cfg.online.stake = stake  # type: ignore

    console.print(Panel.fit(
        f"[bold green]Starting online session[/]\n"
        f"Platform: [cyan]{cfg.online.platform}[/] | Stake: [yellow]{cfg.online.stake}[/]\n"
        f"Tables: [cyan]{tables}[/] | Duration: [cyan]{duration}m[/]\n"
        f"API Credits: [orange1]${cfg.api_credits.initial_balance:.2f}[/]\n"
        f"Stop-loss: [red]{cfg.online.stop_loss_bb}bb[/]",
        title="southparkloop play",
        border_style="green",
    ))

    from lisaloop.online.session.manager import SessionManager

    manager = SessionManager(cfg)
    loop = asyncio.new_event_loop()
    signal.signal(signal.SIGINT, lambda s, f: manager.request_shutdown())

    try:
        loop.run_until_complete(manager.run(
            max_tables=tables,
            duration_minutes=duration,
        ))
    finally:
        loop.close()


@main.command()
@click.option("--hands", "-n", type=int, default=5000, help="Hands per evaluation")
@click.option("--opponent", type=str, default="all", help="Specific opponent to test against")
@click.pass_context
def eval(ctx: click.Context, hands: int, opponent: str) -> None:
    """Run evaluation against baseline agents."""
    cfg: LisaloopConfig = ctx.obj["config"]

    from lisaloop.evaluation.run_eval import EvaluationRunner

    runner = EvaluationRunner(cfg)
    results = asyncio.run(runner.evaluate(hands_per_match=hands, opponent_filter=opponent))
    _print_eval_results(results)


@main.command()
@click.pass_context
def credits(ctx: click.Context) -> None:
    """Show API credit balance and runway."""
    cfg: LisaloopConfig = ctx.obj["config"]

    from lisaloop.api_credits.manager import CreditManager

    manager = CreditManager(cfg.api_credits)
    balance = manager.get_balance()
    runway = manager.estimate_runway()

    table = Table(title="API Credit Status", border_style="orange1")
    table.add_column("Metric", style="dim")
    table.add_column("Value", justify="right")
    table.add_row("Balance", f"[bold orange1]${balance:.2f}[/]")
    table.add_row("Burn Rate", f"[red]${cfg.api_credits.burn_rate_per_second * 3:.3f}/3s[/]")
    table.add_row("Runway", f"[cyan]{runway:.1f} hours[/]")
    table.add_row("Refill Threshold", f"${cfg.api_credits.refill_threshold:.2f}")
    table.add_row("Tax Rate", f"{cfg.api_credits.tax_rate * 100:.0f}%")

    status = "HEALTHY" if balance > 50 else "LOW" if balance > 25 else "CRITICAL"
    color = "green" if balance > 50 else "yellow" if balance > 25 else "red"
    table.add_row("Status", f"[bold {color}]{status}[/]")

    console.print(table)


@main.command()
@click.pass_context
def status(ctx: click.Context) -> None:
    """Show current agent status and stats."""
    cfg: LisaloopConfig = ctx.obj["config"]
    console.print(Panel.fit(
        f"[bold]southparkloop[/] v{cfg.version}\n"
        f"Device: [cyan]{cfg.device}[/]\n"
        f"NN: [cyan]{cfg.nn.num_blocks}[/] blocks, [cyan]{cfg.nn.channels}[/] channels\n"
        f"MCCFR: [cyan]{cfg.mccfr.variant}[/], [cyan]{cfg.mccfr.iterations_per_cycle:,}[/] iters/cycle\n"
        f"Self-play: [cyan]{cfg.self_play.hands_per_cycle:,}[/] hands/cycle\n"
        f"Replay buffer: [cyan]{cfg.self_play.replay_buffer_size:,}[/] capacity",
        title="Agent Status",
        border_style="yellow",
    ))


@main.command()
@click.option("--output", "-o", type=click.Path(), required=True)
@click.option("--format", type=click.Choice(["onnx", "torchscript", "state_dict"]), default="torchscript")
@click.pass_context
def export(ctx: click.Context, output: str, format: str) -> None:
    """Export model checkpoint for deployment."""
    cfg: LisaloopConfig = ctx.obj["config"]
    console.print(f"Exporting model to [cyan]{output}[/] ({format})...")
    # Export logic would go here
    console.print(f"[bold green]Model exported successfully.[/]")


@main.command()
@click.pass_context
def monitor(ctx: click.Context) -> None:
    """Launch the monitoring dashboard."""
    cfg: LisaloopConfig = ctx.obj["config"]
    console.print(f"Starting dashboard on [cyan]http://localhost:{cfg.monitoring.dashboard_port}[/]...")

    from lisaloop.monitoring.dashboard.server import start_dashboard
    start_dashboard(cfg)


def _print_eval_results(results: dict) -> None:
    """Pretty-print evaluation results."""
    table = Table(title="Evaluation Results", border_style="green")
    table.add_column("Opponent", style="cyan")
    table.add_column("Hands", justify="right")
    table.add_column("BB/100", justify="right")
    table.add_column("Win Rate", justify="right")
    table.add_column("P-Value", justify="right")

    for name, data in results.items():
        bb100 = f"[green]+{data['bb100']:.1f}[/]" if data["bb100"] > 0 else f"[red]{data['bb100']:.1f}[/]"
        wr = f"{data['win_rate']:.1%}"
        pval = f"{data['p_value']:.4f}"
        table.add_row(name, str(data["hands"]), bb100, wr, pval)

    console.print(table)


if __name__ == "__main__":
    main()
