"""Serializable architecture declarations; expert names carry no model-specific logic."""
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ViewSpec:
    name: str
    dimension: int
    pooling: str = "single"
    unit_sphere: bool = False

    def __post_init__(self):
        if not self.name or "." in self.name or self.dimension < 1:
            raise ValueError("Views need a nonempty dot-free name and positive dimension")
        if self.pooling not in {"single", "attention"}:
            raise ValueError("pooling must be 'single' or 'attention'")


@dataclass(frozen=True)
class ExpertSpec:
    name: str
    views: tuple[ViewSpec, ...]

    def __post_init__(self):
        if not self.name or "." in self.name or not self.views:
            raise ValueError("Experts need a nonempty dot-free name and at least one view")
        if len({v.name for v in self.views}) != len(self.views):
            raise ValueError("View names must be unique within an expert")


@dataclass(frozen=True)
class EnsembleConfig:
    experts: tuple[ExpertSpec, ...]
    hidden_dim: int = 256
    tasks: tuple[str, ...] = ("screening",)
    detach_inputs: bool = True

    def __post_init__(self):
        if not self.experts or len({e.name for e in self.experts}) != len(self.experts):
            raise ValueError("At least one uniquely named expert is required")
        if self.hidden_dim < 1 or not self.tasks or len(set(self.tasks)) != len(self.tasks):
            raise ValueError("Invalid hidden dimension or task names")
        if any(not t or "." in t for t in self.tasks):
            raise ValueError("Task names must be nonempty and dot-free")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        experts = tuple(ExpertSpec(e["name"], tuple(ViewSpec(**v) for v in e["views"]))
                        for e in data["experts"])
        return cls(experts, data.get("hidden_dim", 256), tuple(data.get("tasks", ["screening"])),
                   data.get("detach_inputs", True))
