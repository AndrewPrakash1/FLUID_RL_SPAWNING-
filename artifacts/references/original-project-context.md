# Research Project Context: Hierarchical Credit Assignment and Heterogeneous Specialization in Fluid-Agent Multi-Agent RL

## 1. Project Overview

**Title (working):** Hierarchical Credit Assignment for Spawning Heterogeneous Agents in Fluid Multi-Agent Reinforcement Learning

**Goal:** Develop algorithms that allow agents in *fluid-agent* environments (where the number of agents is not fixed and agents can create new agents) to learn *when* to spawn, *what type* of agent to spawn, and how to correctly assign credit between parent and child agents. The aim is a contribution suitable for top ML venues (NeurIPS, ICLR, ICML).

**Core Research Questions:**
1. How can hierarchical policies improve learning of spawn decisions compared to treating “spawn” as a flat primitive action?
2. How should credit be assigned between a parent that decides to spawn and the child that executes subsequent actions?
3. Can agents learn to spawn specialized (heterogeneous) agent types, and does type-aware credit assignment further improve performance?

**Target Contribution Style:** Algorithmic + empirical (with clear ablations). Theory (convergence / sample complexity) is secondary or future work.

## 2. Background: Fluid-Agent Reinforcement Learning

**Key Paper:**  
Sharma, S., Precup, D., & Perkins, T. J. (2026). *Fluid-Agent Reinforcement Learning*. Proceedings of the 25th International Conference on Autonomous Agents and Multiagent Systems (AAMAS 2026).  
- arXiv: https://arxiv.org/abs/2602.14559  
- ACM: https://dl.acm.org/doi/10.65109/TAXB8518  

**Main Ideas from the Paper:**
- Traditional MARL assumes a fixed number of agents.
- In many real settings, agents can *create* other agents (cells dividing, companies spinning off divisions, etc.).
- Formalization: **Partially Observable Fluid Stochastic Games (POFSG)**.
  - Extends Partially Observable Stochastic Games (POSG).
  - Introduces an “alive function” \( L: S \to 2^I \) that tracks which agents are currently active.
  - Agents have a special “spawn” action that can add new agents (subject to a population ceiling).
- Theoretical results: Existence of stationary mixed-strategy Nash equilibria and finite-horizon subgame-perfect Nash equilibria (by reduction to a fixed-player stochastic game with augmented action spaces).
- Empirical results: On fluid variants of Predator-Prey and Level-Based Foraging (and a new environment PuddleBridge), standard algorithms (especially joint-return methods like VDN and MAPPO) can learn to spawn usefully. Per-agent optimizers (IQL, PPO) are less effective under certain reward structures.
- Open problems explicitly listed:
  - Agent *death* (not just spawning).
  - Equilibrium convergence under learning.
  - Sample complexity under fluid dynamics.
  - Scalability beyond small populations, heterogeneous agents, better exploration, credit assignment.

**Important Limitation for This Project:**  
The paper treats spawning as a flat action and uses off-the-shelf CTDE algorithms. There is no hierarchical structure and no explicit parent–child credit assignment. Heterogeneous types are limited.

## 3. Relevant Game-Theoretic and MARL Concepts

You need working familiarity with the following (not full mastery of game theory):

- **Stochastic Games / Markov Games**: Multi-agent generalization of MDPs. Joint actions determine transitions and each agent receives its own reward.
- **Partially Observable Stochastic Games (POSG)**: Agents receive private observations instead of the full state.
- **Nash Equilibrium**: Joint policy in which no agent can unilaterally improve its expected return.
- **Subgame-Perfect Nash Equilibrium (SPNE)**: Nash equilibrium in every subgame.
- **Centralized Training with Decentralized Execution (CTDE)**: Common paradigm (e.g., MAPPO, VDN, QMIX). Critic sees joint information during training; actors execute with local observations.
- **Credit Assignment in MARL**: Problem of attributing joint returns to individual agents’ actions (classic solutions include COMA-style counterfactuals, value decomposition, etc.). Fluid settings make this harder because of parent–child relationships.

**Recommended reading order:**
1. Background sections of major MARL papers (MAPPO, QMIX, MADDPG) + a MARL survey covering stochastic games / POSGs.
2. The Fluid-Agent paper itself (formalization + experiments + future work).
3. Littman (1994) “Markov games as a framework for multi-agent reinforcement learning” (optional, foundational).

## 4. Proposed Technical Approach

### 4.1 Hierarchical Spawning Policies
- **High-level policy**: Decides whether to spawn, which *type* of agent to spawn (if any), and optionally a goal/context for the child.
- **Low-level policies**: Execute primitive environment actions. Can be type-specific or shared with a type embedding.
- Options-style or feudal-style hierarchy is a natural fit.
- Spawning is *not* treated as just another primitive action in a flat joint action space.

### 4.2 Parent–Child Credit Assignment
Possible mechanisms to explore (pick 1 primary):
- Counterfactual baseline: “What would the return have been if the parent had not spawned this child (or had spawned a different type)?”
- Value functions / critics that explicitly condition on parent–child relationships and child type.
- Eligibility traces or advantage estimators that propagate credit from child outcomes back to the parent’s spawn decision.
- Hybrid: hierarchical policy + dedicated credit mechanism for the high-level spawn action.

### 4.3 Heterogeneous Typed Agents
- Start with a small number of **discrete types** (2–3). Examples:
  - Different speeds / strengths
  - Different observation ranges
  - Explorer vs. exploiter roles
  - Different spawn costs
- Type is a parameter of the high-level spawn action.
- Low-level policies can be type-conditioned.
- Credit assignment should be type-aware (credit for spawning the *right* type at the right time).

### 4.4 Optional Extension: Agent Death
- Allow agents to die (or be removed) under certain conditions.
- Increases dynamism of the population.
- Makes hierarchical decisions and credit assignment more interesting (and harder).
- Recommended only after spawn-only + types is working.

## 5. Experimental Plan (Minimum Viable Strong Paper)

### Environments
1. Fluid Predator-Prey (from the AAMAS paper) — direct baseline.
2. Fluid Level-Based Foraging (from the AAMAS paper).
3. At least one additional environment where specialization and timing of spawning clearly matter (e.g., tasks requiring complementary capabilities, non-trivial spawn costs, or temporary specialists).

### Baselines
- Flat MAPPO / VDN with spawn as a primitive action (AAMAS-style).
- Hierarchical spawning of *identical* agents (ablation).
- Fixed heterogeneous teams (no spawning).
- Your full method (hierarchical + type-aware credit assignment + types).

### Metrics
- Task return / success rate.
- Sample efficiency.
- Spawn rate and type distribution vs. (approximate) optimal.
- Ablations isolating the contribution of hierarchy, credit assignment, and types.

### Desired Results
- Clear gains in performance or sample efficiency over flat baselines.
- Ablations showing that the credit-assignment and/or hierarchical components are responsible.
- Qualitative analysis of learned spawning strategies (when and which type).

## 6. Implementation Guidance

**Do not implement everything from scratch.**

| Component                  | Recommendation                                      |
|---------------------------|-----------------------------------------------------|
| Environments              | Reimplement the fluid gridworlds yourself (simple). |
| Base MARL algorithms      | Use a solid existing library (EPyMARL, clean MAPPO implementations, RLlib, etc.). |
| Hierarchical policies     | Implement yourself.                                 |
| Credit assignment mechanism | Implement yourself.                               |
| Typed agents              | Implement yourself on top of the hierarchical policy. |

**Suggested development order:**
1. Implement one fluid environment + flat MAPPO/VDN baseline that can learn to spawn.
2. Add a simple hierarchical spawn policy (identical agents).
3. Add a credit-assignment mechanism and measure improvement.
4. Introduce discrete types.
5. (Optional) Add agent death.
6. Expand environments and run full ablations.

## 7. Scope Control and Risks

**In scope for this project:**
- Hierarchical spawning
- Parent–child credit assignment
- Discrete heterogeneous types
- (Optional) agent death

**Out of scope (or future work):**
- Full theoretical sample-complexity or convergence bounds (unless they emerge naturally)
- Continuous agent parameters / open-ended evolution of types
- Very large-scale or continuous-control environments in the first paper
- Pure safety / uncontrolled self-replication angles

**Main risks:**
- Results only on toy grids → mitigate by adding at least one more interesting environment.
- Small gains → emphasize sample efficiency + strong ablations.
- Implementation bugs in variable-population handling → test thoroughly with simple cases first.

## 8. Related Work Pointers

- Fluid-Agent RL (AAMAS 2026) — primary baseline and formalization.
- Classic MARL credit assignment: COMA, QMIX, value decomposition methods.
- Hierarchical RL / MARL: options framework, feudal networks, hierarchical multi-agent systems.
- Population-based and variable-population MARL (curriculum approaches, attention-based architectures that handle varying agent counts).
- Self-evolving / dynamic multi-agent systems (recent LLM-agent work is less directly relevant; focus on RL).

## 9. Next Immediate Steps

1. Read the Fluid-Agent paper carefully (formalization, experiments, future work).
2. Set up a clean MARL codebase and reimplement one fluid environment.
3. Reproduce qualitative spawning behavior with a flat baseline.
4. Design the simplest hierarchical + credit assignment variant and implement it.
5. Iterate.

## 10. Notes for Implementation in Cursor

- Keep environment code, algorithm code, and experiment scripts modular.
- Log spawn events, parent–child relationships, and type choices carefully for analysis.
- Use configuration files for easy ablations (flat vs hierarchical, with/without types, etc.).
- Prioritize reproducibility: fixed seeds, clear baselines, saved checkpoints.

---

**Project status:** Planning / early implementation phase.  
**Primary focus:** Hierarchical credit assignment for spawning, with heterogeneous discrete types as a core extension.  
**Secondary / optional:** Agent death.  
**Long-term / separate:** Convergence and sample complexity theory.
