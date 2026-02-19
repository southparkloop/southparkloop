"""
southparkloop — Global configuration via Pydantic Settings.
All hyperparameters, hardware config, API credit management, and runtime flags.
"""
from __future__ import annotations

import os
from enum import Enum
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class DeviceType(str, Enum):
    CPU = "cpu"
    MPS = "mps"       # Apple Silicon
    CUDA = "cuda"
    AUTO = "auto"


class StakeLevel(str, Enum):
    NL10 = "NL10"
    NL25 = "NL25"
    NL50 = "NL50"
    NL100 = "NL100"
    NL200 = "NL200"


class TrainingPhase(str, Enum):
    WARMUP = "warmup"
    SELF_PLAY = "self_play"
    ARENA = "arena"
    DEPLOY = "deploy"
    COOLDOWN = "cooldown"


class NeuralNetConfig(BaseSettings):
    """ResNet + attention architecture config."""
    model_config = SettingsConfigDict(env_prefix="KENNY_NN_")

    num_blocks: int = 12
    channels: int = 256
    attention_heads: int = 8
    attention_dim: int = 64
    policy_head_channels: int = 128
    value_head_channels: int = 64
    dropout: float = 0.05
    activation: Literal["gelu", "swiglu", "relu"] = "gelu"
    use_se_blocks: bool = True          # Squeeze-and-Excitation
    se_ratio: int = 4
    use_ghost_batch_norm: bool = True
    ghost_batch_size: int = 32
    input_planes: int = 52              # Card encoding planes
    action_space_size: int = 38         # Fold, Check, Call, Raise sizes, All-in
    aux_value_heads: int = 3            # Multi-head value (EV, equity, showdown)
    embedding_dim: int = 128
    positional_encoding: bool = True
    weight_init: Literal["kaiming", "xavier", "orthogonal"] = "orthogonal"
    gradient_checkpointing: bool = False
    compile_model: bool = True          # torch.compile for M4
    dtype: Literal["float32", "float16", "bfloat16"] = "float32"


class MCCFRConfig(BaseSettings):
    """Monte Carlo Counterfactual Regret Minimization config."""
    model_config = SettingsConfigDict(env_prefix="KENNY_MCCFR_")

    variant: Literal["external_sampling", "outcome_sampling", "chance_sampling"] = "external_sampling"
    iterations_per_cycle: int = 10_000
    traversals_per_iteration: int = 256
    regret_matching_plus: bool = True
    linear_cfr_weighting: bool = True
    discount_alpha: float = 1.5
    discount_beta: float = 0.0
    discount_gamma: float = 2.0
    pruning_threshold: float = -3e8
    pruning_enabled: bool = True
    avg_strategy_warmup: int = 1000     # Skip first N iters for avg strategy
    blueprint_abstraction_buckets: int = 200
    subgame_solving_enabled: bool = True
    subgame_depth: int = 3
    real_time_search_budget_ms: int = 500
    use_deep_cfr: bool = True           # Neural network approximation
    advantage_memory_size: int = 2_000_000
    strategy_memory_size: int = 2_000_000


class SelfPlayConfig(BaseSettings):
    """Self-play generation parameters."""
    model_config = SettingsConfigDict(env_prefix="KENNY_SP_")

    hands_per_cycle: int = 10_000
    num_parallel_games: int = 64
    temperature: float = 1.0
    temperature_drop_step: int = 30     # Move number to drop temp
    temperature_final: float = 0.1
    dirichlet_alpha: float = 0.3
    dirichlet_epsilon: float = 0.25     # Root noise fraction
    exploration_fraction: float = 0.25
    max_game_length: int = 200          # Max actions per hand
    resign_threshold: float = -0.95     # Resign if value < this
    resign_enabled: bool = False        # Disabled for poker (information hiding)
    replay_buffer_size: int = 5_000_000
    replay_buffer_reuse: int = 8        # Times each sample is used
    priority_sampling: bool = True
    priority_alpha: float = 0.6
    priority_beta: float = 0.4
    priority_beta_schedule: float = 0.001


class TrainingConfig(BaseSettings):
    """Neural network training hyperparameters."""
    model_config = SettingsConfigDict(env_prefix="KENNY_TRAIN_")

    batch_size: int = 2048
    learning_rate: float = 2e-4
    lr_scheduler: Literal["cosine", "cosine_warmup", "linear", "plateau"] = "cosine_warmup"
    warmup_steps: int = 1000
    weight_decay: float = 1e-4
    max_grad_norm: float = 1.0
    epochs_per_cycle: int = 10
    policy_loss_weight: float = 1.0
    value_loss_weight: float = 1.0
    aux_loss_weight: float = 0.25       # Auxiliary value heads
    entropy_bonus: float = 0.01
    kl_penalty: float = 0.0             # KL from prior policy
    ema_decay: float = 0.9999           # Exponential moving average
    use_sam: bool = False               # Sharpness-Aware Minimization
    sam_rho: float = 0.05
    mixed_precision: bool = True
    compile_training: bool = True
    dataloader_workers: int = 4
    pin_memory: bool = True
    prefetch_factor: int = 4


class ArenaConfig(BaseSettings):
    """Arena (model evaluation) settings."""
    model_config = SettingsConfigDict(env_prefix="KENNY_ARENA_")

    hands_per_match: int = 5_000
    win_threshold: float = 0.55         # Must win > 55% to promote
    confidence_interval: float = 0.95
    elo_k_factor: float = 32.0
    num_baseline_agents: int = 5
    historical_checkpoints: int = 10    # Past versions to test against
    duplicate_boards: bool = True       # Same deals for fairness
    position_balanced: bool = True


class OnlinePlayConfig(BaseSettings):
    """Stake casino blackjack session configuration."""
    model_config = SettingsConfigDict(env_prefix="KENNY_ONLINE_")

    platform: Literal["stake", "stake_us", "bc_game"] = "stake"
    game: Literal["blackjack"] = "blackjack"
    stake: StakeLevel = StakeLevel.NL50
    max_tables: int = 4
    session_duration_minutes: int = 120
    break_duration_minutes: int = 15
    stop_loss_hands: int = -50          # Stop-loss in hands (net)
    win_target_hands: int = 200
    table_selection_enabled: bool = True
    auto_rebuy: bool = True
    rebuy_threshold: float = 50.0       # Rebuy when bankroll drops below this
    rebuy_amount: float = 100.0


class APICreditConfig(BaseSettings):
    """API credit management — the survival mechanic."""
    model_config = SettingsConfigDict(env_prefix="KENNY_API_")

    initial_balance: float = 190.41
    burn_rate_per_second: float = 0.00667   # ~$0.02 per 3 seconds
    burn_rate_per_hand: float = 0.002
    burn_rate_inference: float = 0.0001     # Per inference call
    burn_rate_training: float = 0.05        # Per training step
    tax_rate: float = 0.20                  # 20% of winnings to credits
    refill_threshold: float = 25.00         # Trigger refill at this balance
    refill_amount: float = 70.00            # Amount added per refill
    critical_threshold: float = 10.00       # Emergency mode below this
    shutdown_threshold: float = 0.00        # Game over
    emergency_mode_enabled: bool = True
    emergency_inference_only: bool = True   # Disable training in emergency
    balance_file: Path = Path("data/api_credits.json")
    transaction_log: Path = Path("data/credit_transactions.jsonl")


class MonitoringConfig(BaseSettings):
    """Telemetry, alerts, and dashboards."""
    model_config = SettingsConfigDict(env_prefix="KENNY_MON_")

    prometheus_port: int = 9090
    dashboard_port: int = 8080
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_format: Literal["json", "console"] = "json"
    log_file: Path = Path("logs/southparkloop.log")
    metrics_export_interval: int = 10       # Seconds
    alert_webhook_url: str = ""
    alert_on_credit_low: bool = True
    alert_on_losing_streak: int = 20        # Alert after N consecutive losses
    alert_on_error: bool = True
    profiling_enabled: bool = False
    trace_sampling_rate: float = 0.01


class LisaloopConfig(BaseSettings):
    """Root configuration — aggregates all sub-configs."""
    model_config = SettingsConfigDict(
        env_prefix="KENNY_",
        env_file=".env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
    )

    # Meta
    project_name: str = "southparkloop"
    version: str = "0.8.47"
    device: DeviceType = DeviceType.AUTO
    seed: int = 42
    deterministic: bool = True
    data_dir: Path = Path("data")
    checkpoint_dir: Path = Path("data/checkpoints")
    log_dir: Path = Path("logs")

    # Sub-configs
    nn: NeuralNetConfig = Field(default_factory=NeuralNetConfig)
    mccfr: MCCFRConfig = Field(default_factory=MCCFRConfig)
    self_play: SelfPlayConfig = Field(default_factory=SelfPlayConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    arena: ArenaConfig = Field(default_factory=ArenaConfig)
    online: OnlinePlayConfig = Field(default_factory=OnlinePlayConfig)
    api_credits: APICreditConfig = Field(default_factory=APICreditConfig)
    monitoring: MonitoringConfig = Field(default_factory=MonitoringConfig)

    @field_validator("device", mode="before")
    @classmethod
    def resolve_device(cls, v: str) -> str:
        if v == "auto":
            import torch
            if torch.backends.mps.is_available():
                return "mps"
            elif torch.cuda.is_available():
                return "cuda"
            return "cpu"
        return v

    def ensure_dirs(self) -> None:
        """Create all required directories."""
        for d in [self.data_dir, self.checkpoint_dir, self.log_dir,
                  self.data_dir / "replay_buffer", self.data_dir / "arena_results"]:
            d.mkdir(parents=True, exist_ok=True)


def get_config() -> LisaloopConfig:
    """Load config from environment / .env file."""
    config = LisaloopConfig()
    config.ensure_dirs()
    return config
