from collections.abc import Sequence
from dataclasses import dataclass
from time import time

import numpy as np
from numpy.typing import NDArray
import torch
from torchvision.ops import batched_nms
import time
from functools import wraps


def torch_sync_if_cuda_available() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def timed(func):

    @wraps(func)
    def wrapper(*args, **kwargs):

        torch_sync_if_cuda_available()
        start = time.perf_counter()
        result = func(*args, **kwargs)
        torch_sync_if_cuda_available()
        end = time.perf_counter()
        duration = (end - start) * 1000
        return result, duration

    return wrapper


@dataclass
class DetectionResult:
    """Detection tensors and labels with shapes and counts checked at creation."""

    boxes: torch.Tensor
    scores: torch.Tensor
    labels: list[str]

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Check shapes and matching counts, including for zero detections."""
        if self.boxes.ndim != 2 or self.boxes.shape[1] != 4:
            raise ValueError("DetectionResult boxes must have shape (N, 4)")
        if self.scores.ndim != 1 or not len(self.boxes) == len(self.scores) == len(self.labels):
            raise ValueError("DetectionResult boxes, scores, and labels must have matching counts")


def is_valid_image(frame: NDArray[np.uint8]) -> bool:
    """Check if the frame is a non-empty BGR image with shape (H, W, 3)."""
    return frame.ndim == 3 and frame.shape[2] == 3 and frame.size > 0


def get_detection_labels_with_max_confidences(logits: torch.Tensor,
                                              pred_boxes: torch.Tensor,
                                              offsets: torch.Tensor,
                                              labels: list[str],
                                              image_size: tuple[int, int],
                                              threshold: float,
                                              top_k: int,
                                              ) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    """Return one box and joined top-k label per query with a qualifying class.

    Offsets must come from tokenizing ' . '.join(labels) + ' .'. A class score
    is its maximum token probability; separator and special tokens are excluded.
    Qualifying class names are joined in descending confidence order. The box
    score is the highest class probability, not a combined phrase confidence.
    """
    if not labels or top_k < 1:
        raise ValueError("Class labels must be non-empty and top_k must be positive")
    token_offsets = offsets.detach().cpu().tolist()
    class_scores = []
    start = 0
    for label in labels:
        end = start + len(label)
        indices = [
            index for index, (left, right) in enumerate(token_offsets)
            if right > left and left >= start and right <= end and index < logits.shape[-1]
        ]
        if not indices:
            raise ValueError(f"No prompt tokens found for class {label!r}; check prompt truncation")
        class_scores.append(logits[:, indices].sigmoid().amax(dim=-1))
        start = end + 3
    scores, class_ids = torch.stack(class_scores, dim=-1).topk(min(top_k, len(labels)), dim=-1)
    classes_above_threshold = scores > threshold
    queries_with_valid_classes = classes_above_threshold[:, 0]
    joined_labels = [
        " ".join(labels[index] for index in ids[qualifies].tolist())
        for ids, qualifies in zip(
            class_ids[queries_with_valid_classes],
            classes_above_threshold[queries_with_valid_classes],
        )
    ]
    boxes = _normalized_cxcywh_to_absolute_xyxy(pred_boxes[queries_with_valid_classes], image_size)
    return boxes, scores[queries_with_valid_classes, 0], joined_labels


_PROMPT_SEPARATORS = {".", "?"}


def get_detection_labels_from_top_words(logits: torch.Tensor,
                                        pred_boxes: torch.Tensor,
                                        offsets: torch.Tensor,
                                        prompt: str,
                                        image_size: tuple[int, int],
                                        threshold: float,
                                        top_k: int,
                                        ) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    """Return one box and a label of its top-k prompt words per qualifying query.

    Offsets must come from tokenizing `prompt`. Special and separator tokens
    ('.', '?') are excluded. Adjacent sub-tokens form one word, and a word's
    score is its highest sub-token probability. Words repeated in the prompt
    (e.g. 'container' in 'metal container . container .') are merged into one
    word scored by the highest probability across all copies. Words above the
    threshold are joined in descending confidence order, so a qualifier only
    appears when it outranks the other words. The box score is the top word
    probability.
    """
    if top_k < 1:
        raise ValueError("top_k must be positive")
    word_columns: dict[str, list[int]] = {}
    word_start = word_end = -1
    columns: list[int] = []

    def flush_word() -> None:
        if columns:
            word_columns.setdefault(prompt[word_start:word_end], []).extend(columns)
            columns.clear()

    for index, (left, right) in enumerate(offsets.detach().cpu().tolist()[:logits.shape[-1]]):
        if right <= left or prompt[left:right] in _PROMPT_SEPARATORS:
            flush_word()
            continue
        if not columns or left != word_end:
            flush_word()
            word_start = left
        columns.append(index)
        word_end = right
    flush_word()
    if not word_columns:
        raise ValueError("No prompt words found; check the prompt and offsets")

    words = list(word_columns)
    word_scores = torch.stack([logits[:, word_columns[word]].sigmoid().amax(dim=-1) for word in words], dim=-1)
    scores, word_ids = word_scores.topk(min(top_k, len(words)), dim=-1)
    words_above_threshold = scores > threshold
    queries_with_valid_words = words_above_threshold[:, 0]
    joined_labels = [
        " ".join(words[index] for index in ids[qualifies].tolist())
        for ids, qualifies in zip(
            word_ids[queries_with_valid_words],
            words_above_threshold[queries_with_valid_words],
        )
    ]
    boxes = _normalized_cxcywh_to_absolute_xyxy(pred_boxes[queries_with_valid_words], image_size)
    return boxes, scores[queries_with_valid_words, 0], joined_labels


def _normalized_cxcywh_to_absolute_xyxy(boxes: torch.Tensor, image_size: tuple[int, int]) -> torch.Tensor:
    centers, sizes = boxes.chunk(2, dim=-1)
    boxes = torch.cat((centers - sizes / 2, centers + sizes / 2), dim=-1)
    height, width = image_size
    return boxes * boxes.new_tensor([width, height, width, height])


def canonicalize_label(label: str, canonical_classes: Sequence[str]) -> str:
    """Return the label's last word found in canonical_classes, or the label unchanged.

    The last match is the head noun, so 'container crane' maps to 'crane'.
    """
    canonical = set(canonical_classes)
    return next((word for word in reversed(label.split()) if word in canonical), label)


def class_aware_nms(detections: DetectionResult,
                    iou_threshold: float = 0.5,
                    canonical_classes: Sequence[str] = (),
                    ) -> DetectionResult:
    """Return surviving XYXY detections in descending score order.

    Each label is first replaced by its canonical noun (see canonicalize_label),
    so 'shipping container' and 'container' are grouped and returned as
    'container'. Labels without a canonical noun are kept unchanged. Lower-scoring
    boxes are suppressed only when they share the same resulting label and their
    IoU with a kept box exceeds the threshold.
    """
    if not 0 <= iou_threshold <= 1:
        raise ValueError("NMS IoU threshold must be between 0 and 1")

    labels = [canonicalize_label(label, canonical_classes) for label in detections.labels]
    label_ids = {label: index for index, label in enumerate(dict.fromkeys(labels))}

    classes = torch.tensor([label_ids[label] for label in labels],
                           dtype=torch.int64,
                           device=detections.boxes.device,
                           )
    keep = batched_nms(detections.boxes.float(),
                       detections.scores.to(device=detections.boxes.device, dtype=torch.float32),
                       classes,
                       iou_threshold,
                       )
    return DetectionResult(boxes=detections.boxes[keep],
                           scores=detections.scores[keep.to(detections.scores.device)],
                           labels=[labels[index] for index in keep.tolist()],
                           )


def get_supported_fp16(device: str) -> torch.dtype:

    if device != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("GPU is not available. Can't use FP16. Re-initialize without the --fp16 arg.")

    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def mask_to_bbox(mask: NDArray[np.uint8]) -> list[int] | None:
    """Return [x1, y1, x2, y2] with exclusive maxima, or None for an empty mask."""
    if mask.ndim != 2:
        raise ValueError("Mask must have shape (height, width)")
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
