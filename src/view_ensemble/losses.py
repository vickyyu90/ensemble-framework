"""Observed-label screening, ranking, and optional local-view supervision."""
import torch
from torch.nn import functional as F


def activity_ranking_loss(scores, labels, groups, chunk_size=256):
    """Mean softplus(inactive-active), equally weighted across eligible assays."""
    if chunk_size < 1:
        raise ValueError('chunk_size must be positive')
    losses = []
    for group in groups.unique():
        selected = groups == group
        positive = scores[selected & (labels == 1)]
        negative = scores[selected & (labels == 0)]
        if not positive.numel() or not negative.numel():
            continue
        total = scores.sum() * 0.
        for pos in positive.split(chunk_size):
            for neg in negative.split(chunk_size):
                total = total + F.softplus(neg[None, :] - pos[:, None]).sum()
        losses.append(total / (positive.numel() * negative.numel()))
    return torch.stack(losses).mean() if losses else scores.sum() * 0.


def screening_loss(scores, labels, groups, prevalence=None, ranking_weight=1.):
    if scores.shape != labels.shape or groups.shape != labels.shape:
        raise ValueError('Scores, labels, and groups must have matching shapes')
    if not torch.all((labels == 0) | (labels == 1)):
        raise ValueError('Only observed binary labels are accepted')
    bce = F.binary_cross_entropy_with_logits(scores, labels.float(), reduction='none')
    if prevalence is not None:
        prevalence = torch.as_tensor(prevalence, dtype=scores.dtype, device=scores.device)
        if not torch.all((prevalence > 0) & (prevalence < 1)):
            raise ValueError('Training prevalence must lie strictly between 0 and 1')
        bce = bce * torch.where(labels == 1, .5 / prevalence, .5 / (1 - prevalence))
    return bce.mean() + ranking_weight * activity_ranking_loss(scores, labels, groups)


def local_selection_loss(logits, valid, positive, supervised):
    """Place probability mass on annotated candidates; skip unknown/uncovered sites."""
    positive = positive.bool() & valid.bool()
    usable = supervised.bool() & positive.any(-1)
    if not usable.any():
        return logits.sum() * 0.
    scores = logits[usable]
    return (torch.logsumexp(scores.masked_fill(~valid[usable], -torch.inf), -1)
            - torch.logsumexp(scores.masked_fill(~positive[usable], -torch.inf), -1)).mean()
