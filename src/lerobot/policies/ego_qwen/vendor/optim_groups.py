"""Parameter groups for the Qwen backbone and the action expert."""

from __future__ import annotations

import logging
from typing import Any

import torch.nn as nn

logger = logging.getLogger(__name__)

def _no_decay_param_ids(module: nn.Module) -> set[int]:
    """Biases / 1-D vectors, norm weights and embedding tables of ``module``."""
    ids = {id(p) for p in module.parameters() if p.ndim < 2}
    for sub in module.modules():
        if isinstance(sub, nn.Embedding) or "Norm" in type(sub).__name__:
            ids.update(id(p) for p in sub.parameters(recurse=False))
    return ids


def _build_starvla_optim_groups(
    backbone: Any,
    lr_mult_vlm: float = 1.0,
    lr_mult_action: float = 1.0,
    lr_mult_head: float | None = None,
    decay_mult_vlm: float = 1.0,
    decay_mult_action: float = 1.0,
    action_no_decay_split: bool = False,
) -> list[dict[str, Any]]:
    """Build the (qwen_vl_interface, action_model) two-group LR policy.

    Used both by the monkey-patched ``backbone.get_optim_policies`` (for
    forge's ``Qwen3ActionTaskFlow.get_optim_policies`` delegation) and by
    ``Qwen3StarvlaTaskModel.get_optim_policies`` directly. Centralising the
    construction here also lets us run a single sanity check:

        sum(numel of params in groups) == sum(numel of all trainable params)

    Any trainable parameter that lives outside ``qwen_vl_interface`` and
    ``action_model`` would be silently skipped by the optimizer otherwise —
    this assert turns that silent leak into a fail-fast.

    When ``lr_mult_head`` is not None, the output-embedding (lm_head) weight is
    pulled into its own group so the CE head can use a larger LR than the rest
    of the backbone. With tie_word_embeddings=True (our default), lm_head.weight
    IS embed_tokens.weight, so this single tensor carries both the input token
    embeddings and the CE classifier — the group therefore trains input embed +
    output head together at lr_mult_head, while the transformer/visual backbone
    stays at lr_mult_vlm. This is intended (learn the token embeddings fast,
    keep the pretrained backbone slow); no untying required.

    Each group's weight decay is ``decay_mult_* × optimizer weight_decay``.
    With ``action_no_decay_split`` the action_model biases, norm weights and
    embedding tables move to an ``action_model_no_decay`` group (decay 0),
    so decay only acts on the weight matrices.
    """
    groups: list[dict[str, Any]] = []

    # Optionally split the (tied) embedding / lm_head tensor into its own group.
    head_params: list[Any] = []
    if lr_mult_head is not None:
        vl_model = getattr(backbone.qwen_vl_interface, "model", None)
        head_module = None
        if vl_model is not None and hasattr(vl_model, "get_output_embeddings"):
            head_module = vl_model.get_output_embeddings()
        if head_module is None:
            head_module = getattr(vl_model, "lm_head", None)
        if head_module is not None:
            head_params = [p for p in head_module.parameters() if p.requires_grad]
            in_emb = backbone.qwen_vl_interface.model.get_input_embeddings()
            tied = (
                bool(head_params)
                and head_params[0].data_ptr() == in_emb.weight.data_ptr()
            )
            logger.info(
                "lr_mult_head=%.2f: lm_head group covers %s params (tied_to_input_embed=%s)",
                lr_mult_head,
                f"{sum(p.numel() for p in head_params):,}",
                tied,
            )
    head_ids = {id(p) for p in head_params}

    vl_params = [
        p
        for p in backbone.qwen_vl_interface.parameters()
        if p.requires_grad and id(p) not in head_ids
    ]
    if vl_params:
        groups.append(
            {
                "params": vl_params,
                "lr_mult": lr_mult_vlm,
                "decay_mult": decay_mult_vlm,
                "name": "qwen_vl_interface",
            }
        )
    if head_params:
        groups.append(
            {
                "params": head_params,
                "lr_mult": lr_mult_head,
                "decay_mult": decay_mult_vlm,
                "name": "embed_head",
            }
        )
    action_params = [p for p in backbone.action_model.parameters() if p.requires_grad]
    no_decay_ids = (
        _no_decay_param_ids(backbone.action_model) if action_no_decay_split else set()
    )
    action_decay = [p for p in action_params if id(p) not in no_decay_ids]
    action_no_decay = [p for p in action_params if id(p) in no_decay_ids]
    if action_decay:
        groups.append(
            {
                "params": action_decay,
                "lr_mult": lr_mult_action,
                "decay_mult": decay_mult_action,
                "name": "action_model",
            }
        )
    if action_no_decay:
        groups.append(
            {
                "params": action_no_decay,
                "lr_mult": lr_mult_action,
                "decay_mult": 0.0,
                "name": "action_model_no_decay",
            }
        )

    n_in_groups = sum(p.numel() for grp in groups for p in grp["params"])
    n_trainable_total = sum(p.numel() for p in backbone.parameters() if p.requires_grad)
    if n_in_groups != n_trainable_total:
        # Surface which params are not in any group so the fix is one read away.
        accounted_ids = {id(p) for grp in groups for p in grp["params"]}
        missing = [
            (name, tuple(p.shape), p.numel())
            for name, p in backbone.named_parameters()
            if p.requires_grad and id(p) not in accounted_ids
        ]
        raise AssertionError(
            f"optim groups cover {n_in_groups:,} params but backbone has "
            f"{n_trainable_total:,} trainable params; missing "
            f"{n_trainable_total - n_in_groups:,}. Unaccounted parameters "
            f"(name, shape, numel): {missing[:10]}"
            + (f"  ... ({len(missing)} total)" if len(missing) > 10 else "")
        )

    logger.info(
        "starVLA optim groups: vl_params=%s, action_params=%s (no_decay=%s), "
        "total=%s, decay_mult vlm=%s action=%s",
        f"{sum(p.numel() for p in vl_params):,}",
        f"{sum(p.numel() for p in action_params):,}",
        f"{sum(p.numel() for p in action_no_decay):,}",
        f"{n_in_groups:,}",
        decay_mult_vlm,
        decay_mult_action,
    )

    # --- detailed per-group / per-layer dump (names + lr_mult) ---
    id2name = {id(p): n for n, p in backbone.named_parameters()}
    for grp in groups:
        logger.info(
            "[optim-group] name=%s  lr_mult=%s  tensors=%d  params=%s",
            grp["name"],
            grp["lr_mult"],
            len(grp["params"]),
            f"{sum(p.numel() for p in grp['params']):,}",
        )
        for p in grp["params"]:
            logger.info(
                "    [%s] %s  shape=%s",
                grp["name"],
                id2name.get(id(p), "<unknown>"),
                tuple(p.shape),
            )
    # Explicitly report the head-target tensor even if it is frozen (so it is
    # filtered out of the groups above, e.g. under debug freeze_vlm=True).
    if lr_mult_head is not None:
        in_w = backbone.qwen_vl_interface.model.get_input_embeddings().weight
        in_grp = next(
            (g["name"] for g in groups for p in g["params"] if id(p) == id(in_w)),
            "(none: frozen/filtered)",
        )
        logger.info(
            "[optim-group] head-target embed/lm_head: name=%s requires_grad=%s -> group=%s",
            id2name.get(id(in_w), "<unknown>"),
            in_w.requires_grad,
            in_grp,
        )
    return groups
