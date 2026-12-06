"""Load configs/sciloop.toml into frozen dataclasses."""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "sciloop.toml"
_CORE_TABLES = ("paths", "storage", "budget", "model", "training", "normalization", "seeds", "policies")


@dataclass(frozen=True)
class Paths:
    root: Path
    wbm_dir: str
    mp_dir: str
    pretrained_dir: str
    oracle_csv: str
    seed_csv: str
    initial_pool_csv: str
    round1_selected: str
    round1_revealed: str
    experiment_dir: str

    def p(self, rel: str) -> Path:
        return self.root / rel

    @property
    def wbm(self) -> Path:
        return self.root / self.wbm_dir

    @property
    def mp(self) -> Path:
        return self.root / self.mp_dir

    @property
    def pretrained(self) -> Path:
        return self.root / self.pretrained_dir

    def experiment(self, policy: str) -> Path:
        return self.root / self.experiment_dir.format(policy=policy)

    def round_dir(self, policy: str, round_number: int) -> Path:
        return self.experiment(policy) / f"round_{round_number:02d}"


@dataclass(frozen=True)
class Storage:
    drive_remote: str
    backup: bool


@dataclass(frozen=True)
class Budget:
    initial_seed: int
    acquisition_size: int
    n_rounds: int
    oracle_budget: int
    candidate_pool: int
    mp_structures: int
    stability_threshold: float


@dataclass(frozen=True)
class ModelCfg:
    input_dim: int
    d_model: int
    n_heads: int
    n_layers: int
    dropout: float
    ensemble_size: int


@dataclass(frozen=True)
class Training:
    batch_size: int
    inference_batch_size: int
    epochs: int
    learning_rate: float
    weight_decay: float
    grad_clip: float
    allow_tf32: bool


@dataclass(frozen=True)
class Normalization:
    target_mean: float
    target_std: float


@dataclass(frozen=True)
class Seeds:
    base_seed: int
    initial_seed_rng: int
    random_round1_rng: int
    random_round_rng: tuple

    def member_seed(self, round_number: int, member: int) -> int:
        # cell 9: set_seed(SEED + round_number * 100 + member)
        return self.base_seed + round_number * 100 + member


@dataclass(frozen=True)
class Policy:
    name: str
    frozen: bool
    rule: str
    # Optional fields used only by the LLM controller (configs/sciloop_llm.toml).
    planner: str | None = None        # "claude" | "scripted" | "stub"
    replicate: int = 0                # controller RNG stream: default_rng([7310, replicate, round, h])
    variant: str = "full"             # state variant ("full"; ablations are not implemented in S0)


@dataclass(frozen=True)
class Config:
    paths: Paths
    storage: Storage
    budget: Budget
    model: ModelCfg
    training: Training
    normalization: Normalization
    seeds: Seeds
    policies: dict = field(default_factory=dict)
    source: Path | None = None
    extensions: dict = field(default_factory=dict)   # extra top-level tables (e.g. [llm]); raw TOML values

    def policy(self, name: str) -> Policy:
        if name not in self.policies:
            raise KeyError(f"Unknown policy {name!r}; known: {sorted(self.policies)}")
        return self.policies[name]


def load_config(path: str | Path | None = None, root: str | Path | None = None) -> Config:
    """Load the TOML config. `root` overrides paths.root (e.g. a local copy)."""
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, "rb") as f:
        raw = tomllib.load(f)

    paths = dict(raw["paths"])
    paths["root"] = Path(root) if root else Path(paths["root"])
    seeds = dict(raw["seeds"])
    seeds["random_round_rng"] = tuple(seeds["random_round_rng"])

    cfg = Config(
        paths=Paths(**paths),
        storage=Storage(**raw["storage"]),
        budget=Budget(**raw["budget"]),
        model=ModelCfg(**raw["model"]),
        training=Training(**raw["training"]),
        normalization=Normalization(**raw["normalization"]),
        seeds=Seeds(**seeds),
        policies={k: Policy(name=k, **v) for k, v in raw["policies"].items()},
        source=path,
        extensions={k: v for k, v in raw.items() if k not in _CORE_TABLES},
    )
    b = cfg.budget
    assert b.initial_seed + b.n_rounds * b.acquisition_size == b.oracle_budget, "budget arithmetic"
    return cfg
