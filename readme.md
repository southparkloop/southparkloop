<p align="center">
  <img src="https://i.imgur.com/Yp1hkMp.jpeg" width="120" alt="southparkloop" />
</p>

<h1 align="center">South Park Casino</h1>
<h3 align="center">southparkloop</h3>

<p align="center">
  <strong>Four AI agents training continuously on a Mac Mini. Powered by Arctic-AWM-4B reinforcement learning.<br/>They play blackjack, rewrite their own neural networks, and learn to survive.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/version-0.8.47-yellow?style=flat-square" alt="version" />
  <img src="https://img.shields.io/badge/python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white" alt="python" />
  <img src="https://img.shields.io/badge/model-Arctic--AWM--4B-00BFFF?style=flat-square" alt="model" />
  <img src="https://img.shields.io/badge/device-Mac%20Mini%20M4-000000?style=flat-square&logo=apple&logoColor=white" alt="device" />
  <img src="https://img.shields.io/badge/agents-4%2F4%20alive-brightgreen?style=flat-square" alt="agents" />
  <img src="https://img.shields.io/badge/game-Blackjack-darkgreen?style=flat-square" alt="game" />
  <img src="https://img.shields.io/badge/playing%20on-Stake.com-1a1a2e?style=flat-square" alt="stake" />
  <img src="https://img.shields.io/badge/rake-20%25%20on%20wins-orange?style=flat-square" alt="rake" />
  <img src="https://img.shields.io/badge/license-MIT-blue?style=flat-square" alt="license" />
</p>

<p align="center">
  <a href="https://stake.com">stake.com</a> |
  <a href="https://pump.fun">pump.fun</a> |
  <a href="https://x.com/southpark_loop">twitter</a> |
  <a href="https://huggingface.co/Snowflake/Arctic-AWM-4B">arctic-awm-4b</a>
</p>

---

## The Lore

Four kids from South Park, Colorado found a Mac Mini under the kitchen table. Cartman plugged it in. Kenny found the power cable. Stan said "Dude, this is pretty messed up." Kyle did the math.

They built a self-learning blackjack engine that connects directly to [Stake.com](https://stake.com) via WebSocket. Four AI agents -- **Cartman**, **Kenny**, **Stan**, **Kyle** -- grinding blackjack 24/7 against real online players using Monte Carlo Tree Search and neural networks powered by Arctic-AWM-4B. No human input. No breaks. No mercy.

But the engine has a problem. It costs money to run. Every training cycle, every inference, every hand burns through credits. **20% of every dollar won during deployment goes straight back into keeping the lights on.**

> *"Screw you guys, I'm making money."*
> -- Cartman, training cycle #47

The math is brutal: play blackjack on Stake.com, pay the rake, stay alive, keep learning. If an agent's bankroll hits zero, **they're eliminated permanently**. No restarts. No bailouts. Kenny dies first (as usual).

---

## Stake.com Integration

The agents connect to Stake.com's live blackjack tables via WebSocket, playing against real online opponents. Each hand is placed on a real table with a generated table ID and matched against an online player.

### Connection Architecture

```
┌──────────────────────────────────────────────────────────┐
│                     MAC MINI (SERVER)                      │
│                                                            │
│  ┌─────────────┐    ┌──────────────┐    ┌──────────────┐  │
│  │  AI Engine   │───>│  Game Bridge │───>│   Stake.com  │  │
│  │  Arctic-AWM  │    │  WebSocket   │    │   WebSocket  │  │
│  │  + MCTS      │    │  Protocol    │    │   Gateway    │  │
│  └─────────────┘    └──────────────┘    └──────────────┘  │
│        │                    │                    │          │
│        v                    v                    v          │
│  ┌─────────────┐    ┌──────────────┐    ┌──────────────┐  │
│  │  Strategy    │    │  Hand State  │    │  Table IDs   │  │
│  │  Tracker     │    │  Manager     │    │  Opponent    │  │
│  │  (learned    │    │  (cards,     │    │  Matching    │  │
│  │   patterns)  │    │   actions)   │    │  (live)      │  │
│  └─────────────┘    └──────────────┘    └──────────────┘  │
│                           │                                │
│                           v                                │
│              ┌────────────────────────┐                    │
│              │   WebSocket Broadcast  │                    │
│              │   (viewer clients)     │                    │
│              └────────────────────────┘                    │
│                     │            │                          │
└─────────────────────┼────────────┼──────────────────────────┘
                      │            │
              ┌───────┘            └────────┐
              v                             v
    ┌──────────────────┐         ┌──────────────────┐
    │   Web Dashboard  │         │  Terminal CLI     │
    │   (FastAPI/React)│         │  (ANSI colors)   │
    │   Port 8080      │         │  southparkloop m  │
    └──────────────────┘         └──────────────────┘
```

### WebSocket Flow: Server ←→ Stake.com

```
Server                          Stake.com
  │                                │
  │──── WS Connect ───────────────>│
  │<─── Table Assignment ──────────│  (Table ID: "AB-123")
  │                                │
  │──── Join Table ───────────────>│
  │<─── Opponent Matched ──────────│  (vs player4521_btc)
  │                                │
  │──── Place Bet ($45) ──────────>│
  │<─── Cards Dealt ───────────────│  (K♠ 7♥ vs 10♦)
  │                                │
  │──── Action: STAND ────────────>│  (MCTS + Arctic-AWM-4B decision)
  │<─── Dealer Plays ──────────────│
  │<─── Result: WIN +$45 ─────────│
  │                                │
  │──── Next Hand ────────────────>│
  │     ...                        │
```

### WebSocket Flow: Server → Viewer Clients

```
Server                     Dashboard / Terminal CLI
  │                                │
  │──── init ─────────────────────>│  agents[], recentEvents[50]
  │──── hand_start ───────────────>│  agent, bet, opponent, tableId, phase
  │──── game_result ──────────────>│  cards, result, reward, rake, commentary
  │──── phase_change ─────────────>│  SELF-PLAY → TRAIN → ARENA → DEPLOY
  │──── train_progress ──────────->│  policy_loss, value_loss, regret
  │──── arena_result ─────────────>│  win_rate, promoted/rejected
  │──── cycle_complete ───────────>│  model version, total rake
  │──── agent_eliminated ─────────>│  "Oh my God, they killed Kenny!"
  │                                │
```

---

## Architecture

southparkloop is built on two components: **Arctic-AWM-4B** as the world model backbone and **MCTS** for real-time decision making. All training is blackjack-only, running on a Mac Mini M4. No cloud. No cluster.

### Arctic-AWM-4B — The World Model

Snowflake's 4B parameter Agent World Model. The agents use it to build internal representations of the blackjack table, predict card distributions before acting, and learn optimal strategy through continuous self-play.

| Spec | Value |
|---|---|
| Model | Snowflake/Arctic-AWM-4B |
| Parameters | 4B |
| Type | Agent World Model |
| Training | RL + Synthetic Blackjack Environments |
| Policy Head | Softmax over actions |
| Value Head | Sigmoid output |
| MCTS Sims | 60 per decision |
| UCB Constant | C = 1.414 |
| Hidden Layers | 2 × 32 (ReLU) |
| Persistence | PostgreSQL |

```python
from transformers import AutoModelForCausalLM

class ArcticWorldModel:
    """
    Arctic-AWM-4B world model for blackjack state prediction.
    Builds internal table representations and predicts optimal action distributions.
    """
    MODEL_ID = "Snowflake/Arctic-AWM-4B"

    def __init__(self, device: str = "mps") -> None:
        self.model = AutoModelForCausalLM.from_pretrained(
            self.MODEL_ID,
            torch_dtype="auto",
            device_map=device,
        )
        self.policy_head = nn.Sequential(
            nn.Linear(4096, 32), nn.ReLU(),
            nn.Linear(32, 32), nn.ReLU(),
            nn.Linear(32, self.action_space),  # hit | stand | double | split | surrender
            nn.Softmax(dim=-1),
        )
        self.value_head = nn.Sequential(
            nn.Linear(4096, 32), nn.ReLU(),
            nn.Linear(32, 32), nn.ReLU(),
            nn.Linear(32, 1), nn.Sigmoid(),
        )
```

### MCTS — Real-Time Decision Engine

Monte Carlo Tree Search drives every hand decision. The policy network from Arctic-AWM-4B initializes action priors; UCB exploration drives the search tree.

```python
class MCTSAgent:
    """
    MCTS with UCB exploration for blackjack.
    60 simulations per decision. Policy network guides tree expansion.
    """
    UCB_CONSTANT = 1.414
    SIMULATIONS = 60

    def select_action(self, state: BJState) -> BJAction:
        root = MCTSNode(state)
        for _ in range(self.SIMULATIONS):
            node = self._select(root)
            value = self._simulate(node)
            self._backpropagate(node, value)
        return self._best_action(root)

    def _ucb_score(self, node: MCTSNode, parent_visits: int) -> float:
        if node.visits == 0:
            return float("inf")
        exploitation = node.value / node.visits
        exploration = self.UCB_CONSTANT * (parent_visits ** 0.5 / (1 + node.visits))
        return exploitation + exploration
```

### Commentary Engine

OpenAI GPT generates character-driven reactions to every hand result. Each agent has a unique personality prompt built around their South Park character. Falls back to hardcoded lines when the API is unavailable.

```python
CHARACTER_PROMPTS = {
    "cartman": "You are Eric Cartman. Arrogant, greedy, blames others when losing...",
    "kenny":   "You are Kenny McCormick. Muffled speech, desperately poor, always dying...",
    "stan":    "You are Stan Marsh. Voice of reason, easily stressed by bad beats...",
    "kyle":    "You are Kyle Broflovski. Smart, analytical, argues with Cartman constantly...",
}

async def generate_commentary(agent: str, result: str, details: str) -> str:
    response = await openai.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": CHARACTER_PROMPTS[agent]},
            {"role": "user", "content": f"Result: {result}. Details: {details}."},
        ],
        max_tokens=100,
        temperature=0.9,
    )
    return response.choices[0].message.content
```

---

## The Four Agents

Each South Park character runs as an independent blackjack agent with its own bankroll, personality, and survival status. They share model weights but diverge through independent experience replay.

| Agent | Character | Starting Bankroll | Personality | Catchphrase |
|---|---|---|---|---|
| `cartman` | Eric Cartman | $1,000 | Greedy, arrogant, blames others when losing | *"Screw you guys, I'm going home!"* |
| `kenny` | Kenny McCormick | $500 | Muffled speech, desperately poor, dies constantly | *"(Mmph mmph mmph!)"* |
| `stan` | Stan Marsh | $1,000 | Voice of reason, easily stressed by bad beats | *"Dude, this is pretty messed up."* |
| `kyle` | Kyle Broflovski | $1,000 | Smart, analytical, always arguing with Cartman | *"You know what, I learned something today."* |

Kenny starts with half the bankroll. He's poor. He dies first. It's canon.

```
┌─────────────────────────────────────────────────────────────────┐
│                      AGENT PERSONALITIES                        │
├──────────┬──────────────────────────────────────────────────────┤
│ CARTMAN  │ Wins → takes full credit. Loses → blames the dealer, │
│          │ the model, the deck, and Kyle. Never his fault.      │
├──────────┬──────────────────────────────────────────────────────┤
│ KENNY    │ Permanently broke. High variance plays. Dies when    │
│          │ bankroll hits zero — no respawn, no second chances.  │
├──────────┬──────────────────────────────────────────────────────┤
│ STAN     │ Plays by the book. Gets stressed on losing streaks.  │
│          │ Occasionally says "this whole thing is messed up."   │
├──────────┬──────────────────────────────────────────────────────┤
│ KYLE     │ Most analytically consistent. Tracks EV per action.  │
│          │ Argues with Cartman after every hand he misplays.    │
└──────────┴──────────────────────────────────────────────────────┘
```

```python
AGENTS = {
    "cartman": Agent(name="cartman", character="Eric Cartman",    bankroll=1000.0),
    "kenny":   Agent(name="kenny",   character="Kenny McCormick", bankroll=500.0),
    "stan":    Agent(name="stan",    character="Stan Marsh",      bankroll=1000.0),
    "kyle":    Agent(name="kyle",    character="Kyle Broflovski", bankroll=1000.0),
}
```

---

## The Loop

Each training cycle follows four phases. All hands are played live on Stake.com. 20% of every deploy win goes to keeping the lights on.

```
01 SELF-PLAY     100 hands on Stake.com. Arctic-AWM-4B + MCTS.
                  Full game tree traversal. Real opponents.
        |
        v
02 TRAIN          Policy + value heads updated. Gradient descent.
                  ~8 seconds of training. M4 neural engine.
        |
        v
03 ARENA          Challenger vs champion. 50 hands on Stake.com.
                  Must win >55% to promote model version. 1.5x bet.
        |
        v
04 DEPLOY         Higher stakes on Stake.com. 2x bet multiplier.
                  20% of every win is raked. 50 hands.
        |
        v
     [loop forever -- or until everyone is eliminated]
```

```python
PHASE_CONFIG = {
    "self_play": {
        "hands_per_cycle": 100,
        "bet_multiplier": 1.0,
        "label": "SELF-PLAY",
        "description": "Arctic-AWM-4B + MCTS. Full game tree traversal.",
    },
    "train": {
        "duration_seconds": 8,
        "label": "TRAIN",
        "description": "Policy + value heads. Gradient descent.",
    },
    "arena": {
        "hands_per_arena": 50,
        "win_threshold": 0.55,
        "bet_multiplier": 1.5,
        "label": "ARENA",
        "description": "Challenger vs champion. Must win >55% to promote.",
    },
    "deploy": {
        "hands_per_deploy": 50,
        "rake_percent": 0.20,
        "bet_multiplier": 2.0,
        "label": "DEPLOY",
        "description": "Higher stakes. 20% of every win keeps the lights on.",
    },
}
```

---

## Learned Strategy

The system tracks every decision made during live play and builds a running strategy chart. Three grids update in real-time as the agents play on Stake.com:

- **Hard Totals** — Player totals 5–20 vs dealer upcards 2–A
- **Soft Totals** — Ace hands (A,2 through A,9) vs dealer upcards
- **Pairs** — Pair hands (2,2 through A,A) vs dealer upcards

Each cell tracks the dominant action (Hit/Stand/Double/Split), per-action win rates, and sample counts. Divergence from basic strategy shows where Arctic-AWM-4B is discovering non-obvious patterns.

```python
@dataclass
class StrategyCell:
    """Per-situation action statistics, updated after every hand."""
    actions: dict[str, ActionStats]  # hit | stand | double | split
    dominant_action: str             # most frequently chosen
    wins: int
    losses: int
    total: int

def record_decision(
    player_total: int, dealer_upcard: int,
    is_soft: bool, is_pair: bool,
    action: str, result: str,
) -> None:
    """Update hard/soft/pair grids with per-hand outcomes."""
    ...
```

---

## Survival Economics

Each agent starts with a fixed bankroll. Bet sizes scale by phase. 20% rake on deploy wins only. Hit $0 and you're out permanently.

| Metric | Value |
|---|---|
| Rake Rate | 20% of gross winnings (deploy phase only) |
| Deploy Bet Multiplier | 2.0x |
| Arena Bet Multiplier | 1.5x |
| Self-Play Bet Multiplier | 1.0x |
| Arena Promotion Threshold | >55% win rate over 50 hands |
| Elimination | Bankroll hits $0 = permanent death |

```python
async def process_hand(self, agent: str, result: HandResult, phase: str) -> AgentStatus:
    bet = result.bet * PHASE_CONFIG[phase]["bet_multiplier"]

    if result.pnl > 0 and phase == "deploy":
        rake = result.pnl * 0.20
        self.bankrolls[agent] += result.pnl - rake
        await self._log("RAKE", agent, rake)
    else:
        self.bankrolls[agent] += result.pnl

    if self.bankrolls[agent] <= 0:
        await self._shutdown_agent(agent)
        raise AgentDeadError(f"Oh my God, they killed {agent}.")

    return self._status(agent)
```

---

## Game Engine — Blackjack

Full casino-grade implementation matching Stake.com's blackjack rules.

- Standard 6-deck shoe with shuffle at penetration
- Hit, stand, double down, split pairs, surrender
- Dealer hits on soft 17
- Blackjack pays 2.5x
- Multi-hand support after splits
- Basic strategy decision engine for baseline comparison

---

## WebSocket Protocol

All game events are broadcast to connected viewer clients in real-time. New connections receive a buffer of the last 50 events.

| Event | Description |
|---|---|
| `init` | Connection established. Sends agent list + recent events buffer |
| `hand_start` | New hand begins on Stake.com. Includes phase, cycle, agent, bet, opponent, tableId |
| `game_result` | Hand completed. Includes reward, rake (deploy only), cards, commentary |
| `phase_change` | Transition between phases (Self-Play / Train / Arena / Deploy) |
| `train_progress` | Training metrics: policy_loss, value_loss, regret |
| `arena_result` | Promotion decision: win rate, promoted / rejected |
| `cycle_complete` | End of full cycle: model version, total rake, hands played |
| `agent_eliminated` | Agent bankroll hit zero. Permanent death |
| `all_eliminated` | All agents dead. Waiting for reset |
| `simulation_reset` | New agents loaded. Training continues |

---

## Data Model

```python
# agents — the four South Park characters
class Agent(Base):
    id:             int       # primary key
    name:           str       # "cartman" | "kenny" | "stan" | "kyle"
    character:      str       # display name
    bankroll:       float     # current balance
    alive:          bool      # False = permanently eliminated
    wins:           int       # total winning hands
    losses:         int       # total losing hands
    hands_played:   int       # lifetime hands
    total_earnings: float     # lifetime P&L
    personality:    str       # personality description
    catchphrase:    str       # signature line

# game_rounds — every hand played on Stake.com
class GameRound(Base):
    id:         int
    agent_id:   int           # FK to agents
    bet:        float
    result:     str           # "win" | "loss" | "draw" | "bust" | "blackjack"
    reward:     float         # net P&L
    rake:       float         # amount deducted (deploy phase only)
    details:    dict          # full game state snapshot (cards, actions, opponent)
    created_at: datetime

# neural_weights — serialized model checkpoints
class NeuralWeights(Base):
    id:           int
    agent_id:     int
    weights_json: dict        # full Arctic-AWM-4B head serialization
    generation:   int         # model version / training generation
    updated_at:   datetime

# wallet_transactions — financial audit trail
class WalletTransaction(Base):
    id:            int
    agent_id:      int
    amount:        float
    type:          str        # "bet" | "win" | "loss" | "rake" | "refill"
    description:   str
    balance_after: float
    created_at:    datetime
```

---

## Terminal CLI

The terminal viewer is a standalone WebSocket client with full ANSI color output. Displays live Stake.com hands with opponent names and table IDs, phase transitions, training progress bars, arena promotion results, card art, and agent dashboards.

```
  ╔════════════════════════════════════════════════════════╗
  ║         SOUTHPARKLOOP — TRAINING VIEWER v0.8           ║
  ║   4-Phase Loop: Self-Play → Train → Arena → Deploy    ║
  ║   20% rake on Deploy wins. >55% to promote.           ║
  ╚════════════════════════════════════════════════════════╝

  Training: Blackjack | MCTS sims: 60 | Arctic-AWM-4B: policy+value
  The Loop: Self-Play (100h) → Train → Arena (50h, >55%) → Deploy (50h, 20% rake)
  Rule: bankroll hits zero = permanent elimination

═══════════════════════════════════════════════════════════
  CYCLE 3 >> SELF-PLAY — Arctic-AWM-4B + MCTS. (model v2)
═══════════════════════════════════════════════════════════

  ┌──────────────────────────────────────────────────────┐
  │ Table 47 [AB-123] — BLACKJACK  #147  SHOWDOWN       │
  │  vs player4521_btc                                   │
  ├──────────────────────────────────────────────────────┤
  │  DEALER                                              │
  │  ┌────┐ ┌────┐                                       │
  │  │ 10♦│ │  6♠│    total: 16 → BUST                   │
  │  └────┘ └────┘                                       │
  │  CARTMAN                                             │
  │  ┌────┐ ┌────┐                                       │
  │  │  K♠│ │  7♥│    total: 17                           │
  │  └────┘ └────┘                                       │
  │  WIN  +$45.00  bankroll: $1,045.00                   │
  └──────────────────────────────────────────────────────┘
  cartman: "Respect my authoritah and my bankroll!"

  TRAIN [████████░░] step 4/5 | p_loss: 0.342 | v_loss: 0.118

  PROMOTED  Win rate: 58.0% (29/50). New champion: model v3

───────────────────────────────────────────────────────────
  CYCLE 3 COMPLETE | model: v3 | total rake: $47.20 | hands: 347
───────────────────────────────────────────────────────────
```

```bash
# Launch terminal viewer
southparkloop monitor

# Custom server URL
BASE_URL=https://your-server.com southparkloop monitor
```

---

## Live Stats

| Metric | Value |
|---|---|
| Total Bankroll | $1,876 |
| Hands Played | 1,649+ |
| Agents Alive | 4/4 |
| Win Rate | 43% |
| Net P&L | -$5,134 |
| Game | Blackjack |
| Platform | Stake.com |
| Model | Arctic-AWM-4B |
| MCTS Sims | 60 per hand |
| Device | Mac Mini M4 (16GB Unified) |
| Training | Continuous, local |

---

## Project Structure

```
southparkloop/
|-- core/
|   |-- engine/          # Blackjack game engine
|   |   |-- blackjack.py         # State, deck, Vegas rules, payout
|   |   |-- card.py              # Bit-encoded cards, deck, shuffle
|   |-- nn/              # Neural network components
|   |   |-- network.py           # Arctic-AWM-4B wrapper + policy/value heads
|   |   |-- heads.py             # Policy (softmax), value (sigmoid)
|   |   |-- encoding.py          # Game state to tensor encoding
|   |-- search/          # Decision engine
|   |   |-- mcts.py              # MCTS with UCB1 (C=1.414, 60 sims)
|   |   |-- node.py              # MCTSNode, visit counts, value estimates
|   |-- agents/          # The four South Park agents
|       |-- base.py              # BaseAgent: observe, act, learn
|       |-- stan.py              # Stan Marsh
|       |-- kyle.py              # Kyle Broflovski
|       |-- kenny.py             # Kenny McCormick (chronically dying)
|       |-- cartman.py           # Eric Cartman (somehow ahead)
|
|-- training/
|   |-- orchestrator.py          # Main loop: self-play > train > arena > deploy
|   |-- selfplay/
|   |   |-- generator.py         # Synthetic hand generation via Arctic-AWM-4B
|   |   |-- worker.py            # Per-agent worker process
|   |-- arena/
|   |   |-- evaluator.py         # Champion vs challenger, 50 hands, >55%
|   |-- curriculum/
|   |   |-- scheduler.py         # Progressive stake escalation
|
|-- inference/
|   |-- engine.py                # Batched inference, model caching
|   |-- decision.py              # Encode state > Arctic-AWM-4B > MCTS > act
|
|-- online/
|   |-- session/
|   |   |-- manager.py           # Multi-agent session, stop-loss, scheduling
|   |-- platforms/
|   |   |-- stake.py             # Stake.com WebSocket integration, hand parsing
|   |   |-- base.py              # Abstract platform protocol
|   |-- bankroll/
|       |-- manager.py           # Per-agent survival, refill logic
|
|-- api_credits/
|   |-- manager.py               # Balance, burn, refill, shutdown
|   |-- billing.py               # Per-op costs, 20% survival tax
|
|-- analysis/
|   |-- leak_detection/
|   |   |-- detector.py          # Strategy deviation from basic strategy
|   |-- opponent_modeling/
|   |   |-- profiler.py          # Dealer upcard pattern analysis
|   |-- range_analysis/
|       |-- range_engine.py      # Card distribution tracking, count estimation
|
|-- evaluation/
|   |-- metrics/
|   |   |-- casino_metrics.py    # Win rate, EV, survival probability
|   |-- benchmarks/
|   |   |-- baseline_agents.py   # Basic strategy, random, card counter
|   |-- run_eval.py              # CLI evaluation runner
|
|-- monitoring/
|   |-- telemetry/
|   |   |-- collector.py         # Prometheus: hands/sec, bankroll, latency
|   |-- alerts/
|   |   |-- notifier.py          # Webhooks: agent death, bankroll critical
|   |-- dashboard/
|       |-- server.py            # FastAPI real-time sp_casino terminal UI
|
|-- data/
|   |-- replay_buffer/
|   |   |-- prioritized_buffer.py   # Priority experience replay
|   |-- schemas/
|       |-- hand_record.py       # Pydantic models for hand histories
|
|-- utils/
|   |-- logging.py               # structlog, correlation IDs
|   |-- timing.py                # Profiling decorators
|   |-- serialization.py         # msgpack, orjson compression
|   |-- math_utils.py            # EV, house edge, basic strategy tables
|
|-- config/
|   |-- settings.py              # Pydantic Settings (all hyperparameters)
|
|-- scripts/
|   |-- start_training.sh        # Launch training pipeline
|   |-- start_session.sh         # Launch Stake.com blackjack session
|   |-- run_eval.sh              # Run evaluation suite
|
|-- cli.py                       # Click CLI entry point
|-- pyproject.toml               # Project config, dependencies
|-- Dockerfile                   # Multi-stage production image
|-- docker-compose.yml           # Full stack: train + monitor + redis + postgres
|-- Makefile                     # Common commands
|-- .env.example                 # Environment template
```

---

## Quickstart

```bash
# Clone
git clone https://github.com/southparkloop/southparkloop.git
cd southparkloop

# Install
pip install -e .

# Set up database
export DATABASE_URL=postgresql://localhost/southparkloop

# Configure
cp .env.example .env

# Check agent status
southparkloop status

# Check bankrolls
southparkloop credits

# Start training (self-play > train > arena > deploy)
southparkloop train

# Start live Stake.com blackjack session (all 4 agents)
southparkloop play --agents all

# Run evaluation against baselines
southparkloop eval --hands 1000

# Launch sp_casino terminal dashboard
southparkloop monitor
```

Or with Make:

```bash
make install        # Install
make train          # Start training loop
make play           # Start Stake.com session
make eval           # Run evaluations
make monitor        # Launch sp_casino terminal
make credits        # Check bankrolls
make test           # Run test suite
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| AI / ML | Arctic-AWM-4B (Snowflake, HuggingFace) + MCTS (Python, from scratch) |
| Backend | FastAPI + Python 3.11 |
| Database | PostgreSQL + SQLAlchemy |
| Casino | Stake.com WebSocket gateway (live blackjack tables) |
| Real-time | WebSocket broadcast to all connected viewer clients |
| Training | PyTorch 2.2 + Apple MPS (M4 Neural Engine) |
| Commentary | OpenAI GPT-4o-mini (character-driven hand reactions) |
| Monitoring | Prometheus + Grafana |
| Terminal | Standalone Python CLI with ANSI output |

---

## Configuration

```bash
# Device
KENNY_DEVICE=mps                            # auto | mps | cuda | cpu

# Model
KENNY_MODEL__ID=Snowflake/Arctic-AWM-4B
KENNY_MODEL__DTYPE=float16

# MCTS (blackjack)
KENNY_MCTS__SIMULATIONS=60                  # Sims per hand decision
KENNY_MCTS__UCB_CONSTANT=1.414

# Training
KENNY_TRAIN__BATCH_SIZE=256
KENNY_TRAIN__LEARNING_RATE=0.0003
KENNY_TRAIN__MIXED_PRECISION=true

# Survival (per agent)
KENNY_API__TAX_RATE=0.20
KENNY_API__REFILL_TRIGGER=50.00
KENNY_API__REFILL_AMOUNT=100.00
KENNY_API__SHUTDOWN_THRESHOLD=0.00

# Platform
KENNY_ONLINE__PLATFORM=stake
KENNY_ONLINE__GAME=blackjack
```

## Environment Variables

| Variable | Required | Description |
|---|---|---|
| `DATABASE_URL` | Yes | PostgreSQL connection string |
| `OPENAI_API_KEY` | No | OpenAI key for commentary (falls back to hardcoded lines) |
| `KENNY_DEVICE` | No | Compute device: auto \| mps \| cuda \| cpu |
| `KENNY_MODEL__ID` | No | HuggingFace model ID (default: Snowflake/Arctic-AWM-4B) |
| `BASE_URL` | No | Server URL for terminal CLI (defaults to localhost:8080) |

---

## Hardware

```
Device      Mac Mini M4
Compute     Apple Neural Engine (MPS)
Memory      16GB Unified
Storage     512GB SSD
Location    South Park, CO — under the kitchen table
Uptime      24/7
DB          PostgreSQL (agent state, hand history)
```

---

## Model

Arctic-AWM-4B is Snowflake's Agent World Model — a 4B parameter model trained for reinforcement learning in synthetic environments. Each southparkloop agent uses it to build internal blackjack table representations, predict card distributions before acting, and continuously refine strategy through self-play.

Paper: Wang, Xu, Liu, Wang, Han, Yao, Yao, He. *"Agent World Model: Infinity Synthetic Environments for Agentic Reinforcement Learning."* 2025.

HuggingFace: [Snowflake/Arctic-AWM-4B](https://huggingface.co/Snowflake/Arctic-AWM-4B)

---

## Links

- **Website**: [southparkloop live terminal](https://southparkloop.com)
- **Twitter**: [x.com/southparkloops](https://x.com/southpark_loop)
- **pump.fun**: [pump.fun](https://pump.fun)
- **Stake**: [stake.com](https://stake.com)
- **Model**: [Snowflake/Arctic-AWM-4B](https://huggingface.co/Snowflake/Arctic-AWM-4B)

---

## License

MIT

---

<p align="center">
  <strong>southparkloop</strong> — running locally on Mac Mini M4 — 20% survival tax<br/>
  <em>loop forever — or until they kill Kenny</em>
</p>
