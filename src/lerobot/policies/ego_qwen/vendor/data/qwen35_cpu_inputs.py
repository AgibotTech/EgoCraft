"""CPU-only Qwen input construction shared by training and loader workers."""

import logging
from typing import ClassVar

import torch

from lerobot.policies.ego_qwen.vendor.utils import fine_profile

logger = logging.getLogger(__name__)

IGNORE_INDEX = -100
IMAGE_TOKEN_INDEX = 248056
VIDEO_TOKEN_INDEX = 248057
DEFAULT_IMAGE_TOKEN = "<image>"  # noqa: S105
DEFAULT_VIDEO_TOKEN = "<video>"  # noqa: S105

_ACTION_TOKEN_MIN = 248077
_ACTION_TOKEN_MAX = 248077 + 2047

_STUB_INDICES_BY_ROBOT_TYPE: ClassVar[dict[str, tuple[int, ...]]] = {
    # "franka_libero": (2,),  # drop hand_right stub (single-wrist LIBERO)
    # "HumanEgoDex": (1,2),
    # "google_robot": (1,2),
    # "widowx": (1,2),
    # MaxInsights coarse: only top_head is real; G02 left/right wrists are stubs.
    # Camera order after VideoGenPlaceholders: base, left_wrist, right_wrist.
    "maxinsights_human": (1, 2),
}


class Qwen35CPUInputBuilder:
    """Own only a processor; never retain a model, device, or CUDA tensors."""

    def __init__(self, processor):
        self.processor = processor

    def build_qwenvl_inputs(
        self,
        images,
        instructions,
        solutions=None,
        image_mask=None,
        robot_types=None,
        **kwargs,
    ):
        """Build model inputs from raw data (images + instructions + optional solutions).

        ``image_mask`` (optional, deprecated for stub identification): per-sample
        list of bool with the same length and order as ``images[i]``. Historically
        used to mark stub / placeholder images so that
        ``_zero_invalid_image_patches_in_attention_mask`` could zero them out
        post-processor. Since LIBERO's hand_right stub is now injected at the
        dataset layer (and G01Inputs marks every present camera as valid), the
        mask has lost its "this is a stub" semantics on the LIBERO path. The
        ``robot_types`` argument supersedes it for stub identification: if
        provided, stub PIL images are physically removed from each sample's
        list **before** ``apply_chat_template``, and
        ``_zero_invalid_image_patches_in_attention_mask`` is skipped (no stub
        tokens reach the processor). When ``robot_types`` is None, the legacy
        attention-mask zeroing path runs (back-compat for callers that still
        pass image_mask only).

        ``robot_types`` (optional): per-sample list of strings (e.g.
        ``"franka_libero"``, ``"g2a_sim"``). Used to look up
        ``_STUB_INDICES_BY_ROBOT_TYPE`` and drop stub images from the PIL list
        before feeding the processor. For Ego samples, ``image_mask`` remains
        authoritative even when ``robot_types`` is provided: missing wrists
        are removed and a sample with no valid image is rejected.
        """
        # ── Step 1: drop stub PIL images per robot_type ──────────────────
        # Done before ``apply_chat_template`` so the processor never emits
        # ``<|image_pad|>`` tokens for the stub. Result: LIBERO samples have
        # 2 image brackets, three-camera samples have 3, processor left-pads
        # the shorter ones automatically.
        if robot_types is not None:
            if len(robot_types) != len(images):
                raise ValueError(
                    f"robot_types length {len(robot_types)} != images batch "
                    f"size {len(images)}"
                )
            filtered_images = []
            for imgs, rt in zip(images, robot_types, strict=True):
                drop_idx = _STUB_INDICES_BY_ROBOT_TYPE.get(rt, ())
                if rt in ("ego3", "HumanEgoDex", "umi") and image_mask is not None:
                    row_idx = len(filtered_images)
                    if len(image_mask) != len(images) or len(
                        image_mask[row_idx]
                    ) != len(imgs):
                        raise ValueError(
                            "Ego image_mask does not match the decoded cameras"
                        )
                    keep = [
                        img
                        for k, img in enumerate(imgs)
                        if k not in drop_idx and image_mask[row_idx][k]
                    ]
                    if not keep:
                        raise ValueError(
                            "Ego sample has no valid RGB images for the VLM"
                        )
                    filtered_images.append(keep)
                elif drop_idx:
                    keep = [img for k, img in enumerate(imgs) if k not in drop_idx]
                    filtered_images.append(keep)
                else:
                    filtered_images.append(list(imgs))
            images = filtered_images

        messages = []
        assert len(images) == len(instructions), (
            "Images and instructions must have the same length"
        )
        for imgs, instruction in zip(images, instructions, strict=False):
            content = [{"type": "image", "image": img} for img in imgs]

            # CoT wrapping lives in the data transform layer
            # (lerobot.policies.ego_qwen.vendor.data.transform.pi_transforms.WrapTaskAsCoT).
            # `instruction` arriving here is already the final prompt string;
            # do not re-wrap.
            content.append({"type": "text", "text": instruction})
            msg = [{"role": "user", "content": content}]

            if solutions is not None:
                solution = solutions[len(messages)]
                msg.append(
                    {
                        "role": "assistant",
                        "content": [{"type": "text", "text": solution}],
                    }
                )
            messages.append(msg)

        with fine_profile.region("qwen/processor"):
            batch_inputs = self.processor.apply_chat_template(
                messages,
                tokenize=True,
                padding=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            )

        if image_mask is not None and robot_types is None:
            # Legacy attention-mask zeroing path. Only used when callers
            # rely on image_mask alone for stub identification (e.g. older
            # inference paths). When robot_types is provided, stub PIL
            # images have already been physically dropped above and the
            # processor has emitted no <|image_pad|> tokens for them — no
            # post-hoc attention zeroing needed.
            self._zero_invalid_image_patches_in_attention_mask(
                batch_inputs=batch_inputs,
                images=images,
                image_mask=image_mask,
            )

        if solutions is not None:
            action_token_min = _ACTION_TOKEN_MIN
            action_token_max = _ACTION_TOKEN_MAX
            labels = batch_inputs["input_ids"].clone()
            for i in range(labels.size(0)):
                seq = labels[i]
                mask_seq = (seq >= action_token_min) & (seq <= action_token_max)
                nonzero_indices = torch.nonzero(mask_seq, as_tuple=False)
                if nonzero_indices.numel() > 0:
                    first_action_index = nonzero_indices[0].item()
                    seq[:first_action_index] = IGNORE_INDEX
                else:
                    seq[:] = IGNORE_INDEX
                    logger.warning(
                        "No action token found in sequence; please check action-tokenized tokenizer in "
                        "starVLA/model/modules/vlm/tools/add_qwen_special_tokens/README.md"
                    )

            labels[labels == self.processor.tokenizer.pad_token_id] = -100
            batch_inputs["labels"] = labels

        return batch_inputs

    def _zero_invalid_image_patches_in_attention_mask(
        self,
        batch_inputs,
        images,
        image_mask,
    ) -> None:
        """In-place AND ``batch_inputs['attention_mask']`` with per-image
        validity.

        Uses ``batch_inputs['image_grid_thw']`` (returned by the Qwen
        processor) to compute each image's exact patch-token count via
        ``num_image_tokens = grid.prod() // merge_size**2`` — the same
        formula the processor uses internally to expand ``<|image_pad|>``.
        For images whose ``image_mask[i][k]`` is ``False``, the corresponding
        slice of ``attention_mask`` is zeroed.
        """
        if "attention_mask" not in batch_inputs:
            return
        if len(image_mask) != len(images):
            raise ValueError(
                f"image_mask outer length {len(image_mask)} != images batch "
                f"size {len(images)}"
            )

        image_token_id = int(self.processor.image_token_id)
        merge_size = int(self.processor.image_processor.merge_size)
        image_grid_thw = batch_inputs["image_grid_thw"]
        tokens_per_image = (image_grid_thw.prod(dim=-1) // (merge_size**2)).tolist()

        # Vision boundary special tokens. Each image in the chat-templated
        # input_ids is structured as: <|vision_start|> <|image_pad|>×N <|vision_end|>.
        # For invalid (stub / black) images we zero the whole bracket — including
        # the boundary tokens — not just the inner image_pad run.
        vision_start_id = int(
            self.processor.tokenizer.convert_tokens_to_ids("<|vision_start|>")
        )
        vision_end_id = int(
            self.processor.tokenizer.convert_tokens_to_ids("<|vision_end|>")
        )
        unk_id = (
            int(self.processor.tokenizer.unk_token_id)
            if self.processor.tokenizer.unk_token_id is not None
            else -1
        )
        if vision_start_id == unk_id or vision_end_id == unk_id:
            raise RuntimeError(
                "Tokenizer does not recognize <|vision_start|> / <|vision_end|>; "
                "Qwen chat-template assumption violated."
            )

        total_images_declared = sum(len(v) for v in image_mask)
        if total_images_declared != len(tokens_per_image):
            raise ValueError(
                f"image_mask declares {total_images_declared} images but "
                f"image_grid_thw has {len(tokens_per_image)} entries; "
                "alignment broken."
            )

        input_ids = batch_inputs["input_ids"]
        attention_mask = batch_inputs["attention_mask"]
        if not attention_mask.is_contiguous():
            attention_mask = attention_mask.contiguous()
            batch_inputs["attention_mask"] = attention_mask

        img_cursor = 0
        for row_idx, per_sample_validity in enumerate(image_mask):
            if all(per_sample_validity):
                img_cursor += len(per_sample_validity)
                continue

            row_ids = input_ids[row_idx]
            positions = (row_ids == image_token_id).nonzero(as_tuple=True)[0]
            offset = 0
            for image_idx_in_row, valid in enumerate(per_sample_validity):
                n = tokens_per_image[img_cursor]
                slice_positions = positions[offset : offset + n]
                if not valid:
                    if slice_positions.numel() == 0:
                        raise RuntimeError(
                            f"row={row_idx} img_in_row={image_idx_in_row}: "
                            "empty image-token slice for an invalid image."
                        )
                    s_pos = int(slice_positions[0].item())
                    e_pos = int(slice_positions[-1].item())

                    # Verify boundary tokens before extending. Fail-fast if
                    # the chat template ever drops the [start, pad×N, end]
                    # contract — silent miscoverage would corrupt training.
                    actual_before = int(row_ids[s_pos - 1].item())
                    actual_after = int(row_ids[e_pos + 1].item())
                    if actual_before != vision_start_id:
                        raise RuntimeError(
                            f"row={row_idx} img_in_row={image_idx_in_row}: "
                            f"token at position {s_pos - 1} is {actual_before}, "
                            f"expected vision_start_id={vision_start_id}."
                        )
                    if actual_after != vision_end_id:
                        raise RuntimeError(
                            f"row={row_idx} img_in_row={image_idx_in_row}: "
                            f"token at position {e_pos + 1} is {actual_after}, "
                            f"expected vision_end_id={vision_end_id}."
                        )

                    # Zero [vision_start, image_pad×N, vision_end] in one shot.
                    attention_mask[row_idx, s_pos - 1 : e_pos + 2] = 0
                offset += n
                img_cursor += 1
