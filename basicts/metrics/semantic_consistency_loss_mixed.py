"""Sampled SCC with label-invariant, equally weighted metadata similarities.

Keep STEncoder's existing return: torch.cat([meta_cat, meta_num], dim=-1).
Fit metadata statistics ONCE on all pretraining seen nodes, save them, and reuse
the same statistics during adaptation. Do not refit on each sampled node split.

Example:
    stats = fit_scc_metadata(pretraining_seen_metadata)
    torch.save(stats, "scc_metadata_stats.pt")
    loss, diagnostics = semantic_consistency_loss_sample(
        attn, meta_node, unseen_idx, seen_idx,
        **stats, return_diagnostics=True,
    )

Categorical columns: District, County, Fwy, Type, Direction (first five columns).
Type is omitted by default; other constant categorical fields are omitted when
fitting. Numerical columns follow the five categorical columns. This module
standardizes only the SCC similarity input, not the forecasting encoder input.
"""

import torch
import torch.nn.functional as F


def _static_metadata(meta):
    if meta.ndim == 3:
        # This is valid because the supplied dataset repeats static metadata.
        meta = meta[0]
    if meta.ndim != 2:
        raise ValueError("meta must have shape [N, C] or [B, N, C].")
    return meta.detach()


@torch.no_grad()
def fit_scc_metadata(
    seen_meta,
    categorical_dim=5,
    categorical_indices=(0, 1, 2, 4),
    eps=1e-8,
):
    """Fit on pretraining seen-node metadata, not random per-iteration splits.

    Returns keyword arguments for semantic_consistency_loss_sample. Store this
    dictionary with the experiment/checkpoint and reuse it in later stages.
    The mean/std refer to whatever numerical representation is supplied here;
    all later calls must use that same representation and column order.
    """
    meta = _static_metadata(seen_meta).float().cpu()
    if meta.shape[0] == 0 or not 0 < categorical_dim < meta.shape[1]:
        raise ValueError("Provide seen nodes with categorical AND numerical fields.")
    if not torch.isfinite(meta).all():
        raise ValueError("Handle missing/nonfinite metadata before fitting SCC.")
    fields = tuple(int(i) for i in categorical_indices)
    if len(set(fields)) != len(fields) or any(
        i < 0 or i >= categorical_dim for i in fields
    ):
        raise ValueError("categorical_indices must be distinct categorical columns.")
    fields = tuple(i for i in fields if (meta[:, i] != meta[0, i]).any())
    if not fields:
        raise ValueError("No varying categorical fields exist in the fit metadata.")
    numerical = meta[:, categorical_dim:]
    mean = numerical.mean(dim=0)
    std = numerical.std(dim=0, unbiased=False)
    # A constant numerical field has unit scale instead of division by zero.
    std = torch.where(std > eps, std, torch.ones_like(std))
    return {
        "categorical_dim": categorical_dim,
        "categorical_indices": fields,
        "numerical_mean": mean,
        "numerical_std": std,
    }


@torch.no_grad()
def mixed_metadata_similarity(
    meta,
    anchor_idx,
    candidate_idx,
    *,
    categorical_dim,
    categorical_indices,
    numerical_mean,
    numerical_std,
):
    """Return [A, M]: 0.5 * category-match fraction + 0.5 * numerical cosine.

    Category IDs are used only for equality, never as numerical magnitudes.
    Numerical cosine is in [-1, 1]; the mixed similarity is in [-0.5, 1].
    A zero numerical vector has cosine zero, following F.normalize behavior.
    """
    meta = _static_metadata(meta)
    device = meta.device
    anchors = torch.as_tensor(anchor_idx, dtype=torch.long, device=device)
    candidates = torch.as_tensor(candidate_idx, dtype=torch.long, device=device)
    fields = tuple(categorical_indices)
    if not fields:
        raise ValueError("At least one categorical field must be selected.")
    if len(set(fields)) != len(fields) or any(
        i < 0 or i >= categorical_dim for i in fields
    ):
        raise ValueError("Invalid categorical_indices.")
    mean = torch.as_tensor(numerical_mean, device=device, dtype=torch.float32)
    std = torch.as_tensor(numerical_std, device=device, dtype=torch.float32)
    expected = meta.shape[1] - categorical_dim
    if expected <= 0 or mean.shape != (expected,) or std.shape != (expected,):
        raise ValueError("SCC statistics and numerical metadata dimensions differ.")
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std <= 0).any():
        raise ValueError("Numerical statistics must be finite, with positive std.")

    with torch.autocast(device_type=device.type, enabled=False):
        cat_anchor = meta[anchors][:, fields]
        cat_candidate = meta[candidates][:, fields]
        sim_cat = (
            cat_anchor[:, None, :] == cat_candidate[None, :, :]
        ).float().mean(dim=-1)

        num_anchor = (meta[anchors, categorical_dim:].float() - mean) / std
        num_candidate = (meta[candidates, categorical_dim:].float() - mean) / std
        num_anchor = F.normalize(num_anchor, dim=-1, eps=1e-8)
        num_candidate = F.normalize(num_candidate, dim=-1, eps=1e-8)
        sim_num = (num_anchor @ num_candidate.T).clamp(-1.0, 1.0)
        return 0.5 * sim_cat + 0.5 * sim_num


def semantic_consistency_loss_sample_norm(
    attn,
    meta,
    unseen_idx,
    seen_idx,
    temperature=0.1,
    pos_threshold=0.7,
    neg_threshold=0.3,
    num_candidates=256,
    num_pos=8,
    num_neg=32,
    max_anchors=None,
    *,
    categorical_dim,
    categorical_indices,
    numerical_mean,
    numerical_std,
    return_diagnostics=False,
):
    """Sampled SCC; sampling and multi-positive InfoNCE follow the original.

    Required keyword arguments are supplied by **fit_scc_metadata(seen_meta).
    return_diagnostics=True returns (loss, counts); otherwise returns loss only.
    Thresholds retain their original strict inequalities: positive > threshold,
    negative < threshold. Check valid_anchor_ratio after changing the geometry.
    """
    if temperature <= 0 or neg_threshold >= pos_threshold:
        raise ValueError("Require positive temperature and neg_threshold < pos_threshold.")
    if min(num_candidates, num_pos, num_neg) <= 0:
        raise ValueError("Candidate, positive and negative counts must be positive.")
    if max_anchors is not None and max_anchors <= 0:
        raise ValueError("max_anchors must be positive or None.")
    if attn.ndim != 3 or attn.shape[0] == 0:
        raise ValueError("attn must have nonempty shape [B, N, K].")
    device = attn.device
    meta = _static_metadata(meta).to(device=device)
    if meta.shape[0] != attn.shape[1]:
        raise ValueError("Metadata and attention must have the same node order/count.")
    anchors = torch.as_tensor(unseen_idx, dtype=torch.long, device=device)
    seen = torch.as_tensor(seen_idx, dtype=torch.long, device=device)
    if anchors.ndim != 1 or seen.ndim != 1:
        raise ValueError("Node indices must be one-dimensional.")
    diagnostics = {
        "num_anchors": 0,
        "num_candidates": 0,
        "valid_anchor_ratio": 0.0,
        "mean_positive_count": 0.0,
        "mean_negative_count": 0.0,
    }

    def finish(loss):
        return (loss, diagnostics) if return_diagnostics else loss

    if anchors.numel() == 0 or seen.numel() == 0:
        return finish(attn.float().sum() * 0.0)
    if max_anchors is not None and anchors.numel() > max_anchors:
        anchors = anchors[torch.randperm(anchors.numel(), device=device)[:max_anchors]]
    candidate_size = min(num_candidates, seen.numel())
    candidates = seen[torch.randperm(seen.numel(), device=device)[:candidate_size]]
    sim_meta = mixed_metadata_similarity(
        meta, anchors, candidates,
        categorical_dim=categorical_dim,
        categorical_indices=categorical_indices,
        numerical_mean=numerical_mean,
        numerical_std=numerical_std,
    )

    positive_scores = sim_meta.masked_fill(sim_meta <= pos_threshold, -torch.inf)
    negative_scores = (-sim_meta).masked_fill(sim_meta >= neg_threshold, -torch.inf)
    pos_values, pos_local_idx = positive_scores.topk(min(num_pos, candidate_size), dim=-1)
    neg_values, neg_local_idx = negative_scores.topk(min(num_neg, candidate_size), dim=-1)
    pos_valid = torch.isfinite(pos_values)
    neg_valid = torch.isfinite(neg_values)
    valid_anchor = pos_valid.any(dim=-1) & neg_valid.any(dim=-1)
    if return_diagnostics:
        diagnostics.update({
            "num_anchors": anchors.numel(),
            "num_candidates": candidate_size,
            "valid_anchor_ratio": valid_anchor.float().mean().item(),
            "mean_positive_count": pos_valid.sum(dim=-1).float().mean().item(),
            "mean_negative_count": neg_valid.sum(dim=-1).float().mean().item(),
        })
    if not valid_anchor.any():
        return finish(attn.float().sum() * 0.0)

    # Exclude invalid anchors before logsumexp to avoid all-minus-infinity rows.
    anchors = anchors[valid_anchor]
    pos_local_idx = pos_local_idx[valid_anchor]
    neg_local_idx = neg_local_idx[valid_anchor]
    pos_valid = pos_valid[valid_anchor]
    neg_valid = neg_valid[valid_anchor]
    attn_anchor = F.normalize(attn[:, anchors, :].float(), dim=-1)
    attn_candidate = F.normalize(attn[:, candidates, :].float(), dim=-1)
    positive_attn = attn_candidate[:, pos_local_idx, :]
    negative_attn = attn_candidate[:, neg_local_idx, :]
    positive_logits = (
        attn_anchor.unsqueeze(2) * positive_attn
    ).sum(dim=-1) / temperature
    negative_logits = (
        attn_anchor.unsqueeze(2) * negative_attn
    ).sum(dim=-1) / temperature
    positive_logits = positive_logits.masked_fill(~pos_valid.unsqueeze(0), -torch.inf)
    negative_logits = negative_logits.masked_fill(~neg_valid.unsqueeze(0), -torch.inf)
    numerator = torch.logsumexp(positive_logits, dim=-1)
    denominator = torch.logsumexp(torch.cat([positive_logits, negative_logits], dim=-1), dim=-1)
    return finish((denominator - numerator).mean())
