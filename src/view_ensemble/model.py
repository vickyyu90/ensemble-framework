"""Geometry-aware multi-expert, multi-view learned fusion."""
from dataclasses import dataclass
from collections.abc import Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import EnsembleConfig


@dataclass
class PairView:
    """Paired embeddings [batch, candidates, dimension] and boolean availability."""
    protein: Tensor
    ligand: Tensor
    mask: Tensor

    def to(self, device):
        return PairView(self.protein.to(device), self.ligand.to(device), self.mask.to(device))


def geometry_features(protein, ligand, unit_sphere=False):
    """Coordinates, elementwise interactions, cosine, and optional log radii."""
    pnorm = protein.norm(dim=-1, keepdim=True)
    lnorm = ligand.norm(dim=-1, keepdim=True)
    punit, lunit = F.normalize(protein, dim=-1), F.normalize(ligand, dim=-1)
    cosine = (punit * lunit).sum(-1, keepdim=True)
    if unit_sphere:
        protein, ligand = punit, lunit
        radii = torch.zeros_like(torch.cat([pnorm, lnorm], -1))
    else:
        radii = torch.cat([pnorm.log1p(), lnorm.log1p()], -1)
    return torch.cat([protein, ligand, protein * ligand, (protein - ligand).abs(), cosine, radii], -1)


class SharedValueEncoder(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.block = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.GELU(),
                                   nn.Linear(2 * width, width))
        self.norm = nn.LayerNorm(width)

    def forward(self, value):
        return self.norm(value + self.block(value))


class Ensemble(nn.Module):
    """Fuse any configured number of experts, with one or more views per expert.

    Each expert has dimension-specific adapters, shared across its same-width views.
    All experts share one value encoder. Local views use masked learned attention;
    multi-view experts merge their views before cross-expert fusion. Availability
    flags are explicit inputs to both merging stages.
    """
    def __init__(self, config: EnsembleConfig):
        super().__init__()
        self.config = config
        h = config.hidden_dim
        self.adapters, self.poolers, self.mergers = nn.ModuleDict(), nn.ModuleDict(), nn.ModuleDict()
        for expert in config.experts:
            self.adapters[expert.name] = nn.ModuleDict({
                f"d{d}": nn.Sequential(nn.LayerNorm(4*d+3), nn.Linear(4*d+3, h), nn.GELU())
                for d in sorted({v.dimension for v in expert.views})})
            self.poolers[expert.name] = nn.ModuleDict({
                v.name: nn.Sequential(nn.Linear(h, h), nn.Tanh(), nn.Linear(h, 1))
                for v in expert.views if v.pooling == "attention"})
            if len(expert.views) > 1:
                n = len(expert.views)
                self.mergers[expert.name] = nn.Sequential(nn.Linear(n*h+n, h), nn.GELU(), nn.LayerNorm(h))
        self.shared = SharedValueEncoder(h)
        n = len(config.experts)
        self.fusion = nn.Sequential(nn.Linear(n*h+n, h), nn.GELU(), nn.LayerNorm(h),
                                    nn.Linear(h, h), nn.GELU())
        self.heads = nn.ModuleDict({task: nn.Linear(h, 1) for task in config.tasks})
        self.expert_head = nn.Linear(h, 1)

    def forward(self, experts: Mapping[str, Mapping[str, PairView]]):
        supplied = [v for views in experts.values() for v in views.values()]
        if not supplied:
            raise ValueError("No expert views supplied")
        known = {e.name: {v.name for v in e.views} for e in self.config.experts}
        if set(experts) - set(known) or any(set(v) - known[k] for k, v in experts.items()):
            raise ValueError("Unexpected expert or view name")
        batch, device = supplied[0].protein.shape[0], supplied[0].protein.device
        vectors, availability, global_vectors, global_masks = [], [], [], []
        weights, local_logits, local_masks = {}, {}, {}
        for expert in self.config.experts:
            pooled, flags = [], []
            for spec in expert.views:
                view = experts.get(expert.name, {}).get(spec.name)
                if view is None:
                    zeros = supplied[0].protein.new_zeros((batch, 1, spec.dimension))
                    view = PairView(zeros, zeros, torch.zeros((batch, 1), dtype=torch.bool, device=device))
                p, l, mask = view.protein, view.ligand, view.mask
                if (p.ndim != 3 or p.shape != l.shape or p.shape[0] != batch
                        or p.shape[1] < 1 or p.shape[-1] != spec.dimension or mask.shape != p.shape[:2]
                        or mask.dtype != torch.bool or p.device != device or l.device != device or mask.device != device):
                    raise ValueError(f"Invalid shapes/device/mask for {expert.name}.{spec.name}")
                if spec.pooling == "single" and p.shape[1] != 1:
                    raise ValueError("Single views require exactly one token")
                if self.config.detach_inputs:
                    p, l = p.detach(), l.detach()
                p, l = torch.where(mask[..., None], p, 0.), torch.where(mask[..., None], l, 0.)
                if not torch.isfinite(p).all() or not torch.isfinite(l).all():
                    raise ValueError("Nonfinite available embeddings")
                value = geometry_features(p, l, spec.unit_sphere)
                value = self.shared(self.adapters[expert.name][f"d{spec.dimension}"](value))
                value = torch.where(mask[..., None], value, 0.)
                present = mask.any(-1)
                if spec.pooling == "single":
                    pooled_view = value[:, 0]
                    global_vectors.append(pooled_view); global_masks.append(present)
                else:
                    logits = self.poolers[expert.name][spec.name](value).squeeze(-1)
                    w = logits.masked_fill(~mask, torch.finfo(logits.dtype).min).softmax(-1) * mask
                    w = w / w.sum(-1, keepdim=True).clamp_min(1e-12)
                    pooled_view = (value * w[..., None]).sum(1)
                    key = f"{expert.name}.{spec.name}"
                    weights[key], local_logits[key], local_masks[key] = w, logits, mask
                pooled.append(pooled_view); flags.append(present)
            present = torch.stack(flags, -1).any(-1)
            vector = (self.mergers[expert.name](torch.cat(pooled + [torch.stack(flags, -1).float()], -1))
                      if len(pooled) > 1 else pooled[0])
            vectors.append(torch.where(present[:, None], vector, 0.)); availability.append(present)
        available = torch.stack(availability, -1)
        if not available.any(-1).all():
            raise ValueError("Every pair requires at least one available expert")
        fused = self.fusion(torch.cat(vectors + [available.float()], -1))
        globals_ = (torch.stack(global_vectors, 1) if global_vectors else
                    fused.new_empty((batch, 0, self.config.hidden_dim)))
        return {
            "predictions": {task: head(fused).squeeze(-1) for task, head in self.heads.items()},
            "fused": fused, "expert_vectors": torch.stack(vectors, 1), "available": available,
            "global_vectors": globals_, "global_available": (torch.stack(global_masks, -1)
                if global_masks else torch.empty((batch, 0), dtype=torch.bool, device=device)),
            "global_logits": self.expert_head(globals_).squeeze(-1),
            "attention": weights, "local_logits": local_logits, "local_masks": local_masks,
        }
