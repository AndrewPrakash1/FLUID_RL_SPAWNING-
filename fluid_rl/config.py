"""Configuration objects and YAML loading for Fluid RL experiments.

The run command is fixed (``bash scripts/orx_run.sh`` -> ``python -m
fluid_rl.scripts.train --config configs/run.yaml``). Each experiment branch
changes the committed YAML (or code); the command itself never carries knobs.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict

import yaml


@dataclass
class EnvConfig:
    # Which vendored environment to run (currently only predator_prey wired).
    name: str = "predator_prey"
    n_envs: int = 64
    n_eval_envs: int = 16
    # Training resets randomize initial population + per-episode cap.
    population_explore: bool = True

    # --- Predator-Prey constructor kwargs (upstream fluid_envs) ---
    grid: int = 11
    n_agents: int = 2
    n_preys: int = 12
    max_agents: int = 6
    agent_view_mask: int = 7
    stack_obs: int = 4
    easy_capture: int = 0          # 0 = two predators required; 1 = one captures
    # Penalty when exactly one predator is adjacent to an uncaught prey. The
    # upstream env DEFAULT is -0.5 and it is broadcast to the whole team, but
    # the paper's PredatorPrey.yaml / official rollout set penalty=0.0 (the
    # paper's reward formula has no such term), so we default to 0.0.
    penalty: float = 0.0
    prey_capture_reward: float = 5.0
    # PP sign convention: costs are ADDED to rewards, so penalties are negative.
    # Paper SIP uses c_spawn=10 -> spawn_cost=-10.0; SCP uses c_spawn=50 -> -50.
    spawn_cost: float = -10.0
    step_cost: float = -0.01
    max_steps: int = 100
    scaled_reward: bool = True     # True = size-inverse payoff (SIP); False = SCP
    divide_spawn_cost: bool = True

    # --- Fluid Level-Based Foraging (name: lbf) constructor kwargs ---
    # Typed-spawn testbed: initial agents levels {1,2}, foods {2,3,4,5}, max 4
    # agents, spawn cost 1.0, step cost 0.025 (paper Sec. 6.1.3). Spawned
    # children inherit their parent's level, so child type = parent level.
    grid_size: list = field(default_factory=lambda: [6, 6])
    init_num_agents: int = 2
    num_food: int = 4
    max_level: int = 5
    agent_view: list = field(default_factory=lambda: [11, 11])
    init_agent_levels: list = field(default_factory=lambda: [1, 2])
    init_food_levels: list = field(default_factory=lambda: [2, 3, 4, 5])

    seed: int = 0


@dataclass
class AlgoConfig:
    gamma: float = 0.99
    lr: float = 1e-3
    lr_min: float = 1e-4           # linear LR decay floor (paper: 1e-3 -> 1e-4)
    hidden: int = 128
    dueling: bool = True
    layer_norm: bool = True

    buffer_size: int = 50_000      # transitions (each holds max_agents slots)
    batch_size: int = 256
    learning_starts: int = 1_024
    updates_per_iter: int = 2      # gradient updates per vectorized env step
    target_update_interval: int = 200  # learner updates between hard target syncs
    grad_clip: float = 1.0

    # Epsilon-greedy over the base action distribution.
    eps_start: float = 1.0
    eps_final: float = 0.05
    eps_decay_env_steps: int = 50_000
    # Separate spawn exploration (paper Sec. 5.4): when acting randomly, the
    # spawn action gets probability eps_spawn instead of uniform 1/|A|.
    eps_spawn_max: float = 0.05
    eps_spawn_ramp_env_steps: int = 200_000
    spawn_action: int = 5          # PP action index for SPAWN
    # When False the agent can never output SPAWN (greedy or random): a
    # properly trained no-spawn control, not an accidental credit policy.
    allow_spawn: bool = True

    # --- SECA-2: separate team-level spawn head + centralized team critic ---
    # When True, SPAWN leaves the VDN action space (masked out of its argmax
    # and bootstrap) and is controlled by SpawnActor trained with the team TD
    # advantage from TeamCritic; separate optimizers for actor/critic/VDN.
    spawn_head: bool = False
    spawn_head_lr: float = 1e-3
    spawn_head_hidden: int = 64
    spawn_entropy: float = 0.02
    # Initial bias -3 -> p(spawn) ~ 0.047 per active slot-step: spawns happen
    # within an episode without immediately saturating the cap.
    spawn_init_bias: float = -3.0
    # Mixture exploration floor per active slot: behaviour is
    # (1-eta)*pi + eta*Uniform{0,1}; eta decays from max to min over
    # spawn_explore_decay_env_steps after the warm-up phase. Keeps spawn
    # events sampled so the head cannot collapse to never-spawn.
    spawn_explore_max: float = 0.04
    spawn_explore_min: float = 0.01
    spawn_explore_decay_env_steps: int = 500_000
    # Critic-only warm-up: actor frozen while V_team learns population value.
    spawn_warmup_env_steps: int = 100_000
    # Population potential Phi(n) for team-credit shaping of the spawn head's
    # team reward: r' = r + gamma*(1-done)*Phi(n') - Phi(n). Empty = off.
    # Values for the 12-prey/cap6 economy amortise the counterfactual block
    # value of the optimal expansion (2->5 agents, net +11.25) as +3.75 per
    # spawn and give the 4th spawn its negative marginal (-4.46):
    # immediate shaped spawn reward = -10 + DeltaPhi = +3.75 (x3), -4.46.
    spawn_potential: list = field(default_factory=list)

    # --- Typed hierarchical spawn head (Fluid LBF) ----------------------
    # A centralized high-level head chooses one of {no-spawn, spawn from
    # active slot k} per env step. Under LBF's inherited-level rule the chosen
    # parent slot's level is the child type (1 or 2), so the head jointly
    # decides when to spawn, which parent/type to spawn, and its advantage is
    # attributed to that parent's slot decision (lineage credit to parent).
    # It is trained with a learned GAE block team advantage from a centralized
    # team critic (no oracle potential).
    typed_spawn_head: bool = False
    spawn_block_steps: int = 16        # team rollout block length for GAE
    spawn_gae_lambda: float = 0.95     # GAE lambda for the block advantage
    spawn_adv_normalize: bool = True   # normalize block advantages


@dataclass
class TrainConfig:
    # Total transitions collected across all parallel envs (not vec iterations).
    total_env_steps: int = 300_000
    log_interval_env_steps: int = 2_048
    eval_interval_env_steps: int = 25_000
    eval_episodes: int = 20
    # Deterministic fixed-seed bank used for every checkpoint/run comparison.
    eval_bank_size: int = 32
    # Seed base of the evaluation bank (dev bank during training; use a
    # disjoint seed base for held-out test scoring of final checkpoints).
    eval_bank_seed: int = 20270101
    checkpoint_interval_env_steps: int = 100_000
    seed: int = 0
    device: str = "cpu"
    run_name: str = "flat_vdn_pp"

    env: EnvConfig = field(default_factory=EnvConfig)
    algo: AlgoConfig = field(default_factory=AlgoConfig)


def _resolve_hint(hint: Any) -> Any:
    """Resolve a (possibly string, due to future annotations) type hint."""
    if isinstance(hint, str):
        return globals().get(hint)
    return hint


def _merge(cls, data: Dict[str, Any]):
    """Construct a dataclass, ignoring unknown keys (forward-compatible configs)."""
    if not is_dataclass(cls):
        return data
    data = data or {}
    kwargs: Dict[str, Any] = {}
    for f in fields(cls):
        if f.name not in data:
            continue
        value = data[f.name]
        hint = _resolve_hint(f.type)
        if isinstance(value, dict) and is_dataclass(hint):
            value = _merge(hint, value)
        kwargs[f.name] = value
    return cls(**kwargs)


def load_config(path: str | Path) -> TrainConfig:
    with open(path, "r") as fh:
        raw = yaml.safe_load(fh) or {}
    return _merge(TrainConfig, raw)
