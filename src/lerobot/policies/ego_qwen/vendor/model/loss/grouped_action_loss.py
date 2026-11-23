"""Group means for masked flow-matching errors, independent of group widths."""

import math

import torch


def validate_action_loss_groups(groups, action_dim):
    occupied, names, result = set(), set(), []
    for group in groups:
        name, indices, weight = (
            str(group["name"]),
            tuple(group["indices"]),
            float(group["weight"]),
        )
        if not name.isidentifier() or name in names:
            raise ValueError("Action loss group names must be unique identifiers")
        if not indices or any(
            type(i) is not int or not 0 <= i < action_dim for i in indices
        ):
            raise ValueError(
                "Action loss group indices must be nonempty valid dimensions"
            )
        if len(set(indices)) != len(indices) or occupied.intersection(indices):
            raise ValueError("Action loss groups must not overlap")
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError("Action loss group weights must be finite and positive")
        occupied.update(indices)
        names.add(name)
        result.append({"name": name, "indices": indices, "weight": weight})
    return result


def grouped_flow_matching_loss(prediction, target, mask, groups):
    """Sum weight * group MSE over valid batch/time/channels; empty rows give 0.

    Mask may be (B,1,D) or (B,T,D). Excluded dimensions receive no gradient.
    Groups must partition every supervised dimension; errors use FP32.
    """
    sq = (prediction.float() - target.float()).square()
    mask = mask.to(device=sq.device, dtype=sq.dtype).expand_as(sq)
    covered = torch.zeros(sq.shape[-1], dtype=torch.bool, device=sq.device)
    for group in groups:
        covered[list(group["indices"])] = True
    if bool(mask[..., ~covered].any()):
        raise ValueError("Action loss groups do not cover every supervised dimension")
    total, metrics = sq.sum() * 0, {}
    for group in groups:
        indices = list(group["indices"])
        group_mask = mask[..., indices]
        mean = (sq[..., indices] * group_mask).sum() / group_mask.sum().clamp_min(1)
        total = total + group["weight"] * mean
        metrics[f"raw_{group['name']}"] = mean.detach()
    return total, metrics
