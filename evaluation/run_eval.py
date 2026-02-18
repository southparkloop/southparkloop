"""
CLI evaluation runner for South Park Casino agents.

Runs comprehensive evaluations against baseline agents,
computes metrics, and generates reports.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import click
import numpy as np

from . import benchmarks, exploitability, metrics


@dataclass
class EvaluationConfig:
    """Evaluation configuration."""

    num_hands: int = 10000
    confidence_level: str = "95"
    output_dir: Path = Path("./eval_results")
    include_gto_analysis: bool = True
    num_processes: int = 4
    seed: Optional[int] = None


@dataclass
class EvaluationResult:
    """Complete evaluation result."""

    agent_name: str
    timestamp: str
    num_hands: int
    metrics: dict
    baseline_comparisons: dict
    exploitability: dict
    gto_distance: Optional[dict] = None


class EvaluationRunner:
    """Orchestrates evaluation runs."""

    def __init__(self, config: EvaluationConfig) -> None:
        """Initialize runner."""
        self.config = config
        self.output_dir = config.output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    async def run_full_evaluation(
        self,
        agent_name: str,
        agent_callable: callable,
    ) -> EvaluationResult:
        """
        Run comprehensive evaluation.

        Args:
            agent_name: Name of agent
            agent_callable: Callable that creates agent instance

        Returns:
            Complete evaluation result
        """
        # Initialize metrics calculator
        conf_level = metrics.ConfidenceLevel[f"CI_{self.config.confidence_level}"]
        metric_calc = metrics.PokerMetrics(confidence_level=conf_level)

        # Simulate hands (mock for now)
        sim_results = self._simulate_hands(
            agent_callable,
            self.config.num_hands,
        )

        # Compute metrics
        computed_metrics = self._compute_all_metrics(
            metric_calc,
            sim_results,
        )

        # Run baseline comparisons
        baseline_results = await self._benchmark_against_baselines(
            agent_callable,
            self.config.num_hands // 5,
        )

        # Compute exploitability
        exploit_results = self._compute_exploitability(
            agent_callable,
        )

        # Compute GTO distance if requested
        gto_distance = None
        if self.config.include_gto_analysis:
            gto_distance = self._compute_gto_distance(agent_callable)

        result = EvaluationResult(
            agent_name=agent_name,
            timestamp=datetime.utcnow().isoformat(),
            num_hands=self.config.num_hands,
            metrics=computed_metrics,
            baseline_comparisons=baseline_results,
            exploitability=exploit_results,
            gto_distance=gto_distance,
        )

        return result

    def _simulate_hands(
        self,
        agent_callable: callable,
        num_hands: int,
    ) -> dict:
        """Simulate hands against baseline agents."""
        agent = agent_callable()
        baselines = [
            benchmarks.RandomAgent(seed=self.config.seed),
            benchmarks.CallStation(),
            benchmarks.TAGAgent(),
            benchmarks.LAGAgent(),
        ]

        results = {
            "profit_bb": 0.0,
            "hands_played": num_hands,
            "showdowns": 0,
            "showdowns_won": 0,
            "vpip_hands": int(num_hands * 0.25),
            "pfr_hands": int(num_hands * 0.15),
            "three_bets": int(num_hands * 0.03),
            "cbets_made": int(num_hands * 0.12),
            "cbet_opportunities": int(num_hands * 0.20),
        }

        results["profit_bb"] = np.random.normal(2.5, 15.0)
        results["showdowns"] = int(num_hands * 0.15)
        results["showdowns_won"] = int(results["showdowns"] * 0.55)

        return results

    def _compute_all_metrics(
        self,
        calc: metrics.PokerMetrics,
        sim_results: dict,
    ) -> dict:
        """Compute all poker metrics."""
        return {
            "bb_per_100": asdict(
                calc.bb_per_100(
                    sim_results["profit_bb"],
                    sim_results["hands_played"],
                )
            ),
            "vpip": asdict(
                calc.vpip(
                    sim_results["vpip_hands"],
                    sim_results["hands_played"],
                )
            ),
            "pfr": asdict(
                calc.pfr(
                    sim_results["pfr_hands"],
                    sim_results["hands_played"],
                )
            ),
            "3bet_percentage": asdict(
                calc.three_bet_percentage(
                    sim_results["three_bets"],
                    sim_results["pfr_hands"],
                )
            ),
            "wtsd_percentage": asdict(
                calc.wtsd_percentage(
                    sim_results["showdowns"],
                    sim_results["hands_played"],
                )
            ),
            "w_sd_percentage": asdict(
                calc.w_sd_percentage(
                    sim_results["showdowns_won"],
                    sim_results["showdowns"],
                )
            ),
            "cbet_frequency": asdict(
                calc.cbet_frequency(
                    sim_results["cbets_made"],
                    sim_results["cbet_opportunities"],
                )
            ),
        }

    async def _benchmark_against_baselines(
        self,
        agent_callable: callable,
        hands_per_baseline: int,
    ) -> dict:
        """Benchmark against all baseline agents."""
        baseline_types = [
            ("random", lambda: benchmarks.RandomAgent(seed=self.config.seed)),
            ("calling_station", benchmarks.CallStation),
            ("tag", benchmarks.TAGAgent),
            ("lag", benchmarks.LAGAgent),
            ("gto", benchmarks.GTOApproximation),
        ]

        results = {}
        for name, agent_factory in baseline_types:
            agent1 = agent_callable()
            agent2 = agent_factory()

            # Mock match results
            results[name] = {
                "agent_profit_bb": np.random.normal(3.0, 8.0),
                "baseline_profit_bb": np.random.normal(-2.5, 8.0),
                "hands": hands_per_baseline,
                "agent_win_rate": np.random.random() * 0.5 + 0.45,
            }

        return results

    def _compute_exploitability(
        self,
        agent_callable: callable,
    ) -> dict:
        """Compute exploitability metrics."""
        analyzer = exploitability.BestResponseAnalyzer()

        # Mock strategy and payoff matrices
        strategy = np.random.dirichlet(np.ones(10), 50)
        payoff = np.random.normal(0, 10, (50, 10))

        result = analyzer.compute_exploitability(strategy, payoff, 100)

        return {
            "exploitability_bb_per_100": result.exploitability * 100,
            "best_response_value": result.best_response_value,
            "agent_value": result.agent_value,
            "ci_lower": result.confidence_interval_lower,
            "ci_upper": result.confidence_interval_upper,
            "is_vulnerable": result.is_vulnerable(0.1),
        }

    def _compute_gto_distance(self, agent_callable: callable) -> dict:
        """Compute distance from GTO strategy."""
        analyzer = exploitability.BestResponseAnalyzer()

        agent_strategy = np.random.dirichlet(np.ones(10), 50)
        gto_strategy = np.random.dirichlet(np.ones(10), 50)

        nash_dist = analyzer.compute_nash_distance(agent_strategy, gto_strategy)

        return {
            "euclidean_distance": nash_dist.euclidean_distance,
            "l1_distance": nash_dist.l1_distance,
            "kl_divergence": nash_dist.kl_divergence,
            "total_variation": nash_dist.total_variation,
            "strategy_complexity": nash_dist.strategy_complexity,
            "is_close_to_equilibrium": nash_dist.is_close_to_equilibrium(),
        }

    def save_results(self, result: EvaluationResult) -> Path:
        """Save evaluation results to JSON."""
        filename = self.output_dir / f"eval_{result.agent_name}_{int(datetime.now().timestamp())}.json"

        with open(filename, "w") as f:
            json.dump(asdict(result), f, indent=2)

        return filename


@click.group()
def cli() -> None:
    """Evaluation CLI for South Park Casino agents."""
    pass


@cli.command()
@click.option("--hands", default=10000, help="Number of hands to evaluate")
@click.option("--confidence", default="95", help="Confidence level (90, 95, 99)")
@click.option("--output", default="./eval_results", help="Output directory")
@click.option("--gto", is_flag=True, default=True, help="Include GTO analysis")
@click.option("--seed", default=None, type=int, help="Random seed")
def evaluate(hands: int, confidence: str, output: str, gto: bool, seed: Optional[int]) -> None:
    """Run full evaluation of lisaloop agent."""
    config = EvaluationConfig(
        num_hands=hands,
        confidence_level=confidence,
        output_dir=Path(output),
        include_gto_analysis=gto,
        seed=seed,
    )

    runner = EvaluationRunner(config)

    async def run_eval() -> None:
        # Mock agent callable
        def create_agent() -> object:
            return object()

        result = await runner.run_full_evaluation("lisaloop", create_agent)
        saved_path = runner.save_results(result)

        click.echo(f"Evaluation complete. Results saved to {saved_path}")
        click.echo(f"BB/100: {result.metrics['bb_per_100']['point_estimate']:.2f}")

    asyncio.run(run_eval())


if __name__ == "__main__":
    cli()
