from dataclasses import dataclass

import cv2
from open_vocab_detector import OpenVocabDetector
from numpy.typing import NDArray
import numpy as np
import torch
from transformers.models.grounding_dino.modeling_grounding_dino import GroundingDinoObjectDetectionOutput
import utils


@dataclass
class GroundingDinoInput:
    inputs: dict[str, torch.Tensor]
    offsets: torch.Tensor
    labels: list[str]
    image_size: tuple[int, int]


class GroundingDino(OpenVocabDetector[GroundingDinoInput, GroundingDinoObjectDetectionOutput]):
    """Grounding DINO with up to two joined classes per box and class-aware NMS.

    Frames are OpenCV BGR images. Qualifying class names are joined in descending
    confidence order; returned scores are the highest class token probability.
    """

    def create_model_prompt(self, classes: list[str]) -> str:
        return " . ".join(classes) + " ."

    def preprocess(self, frame: NDArray[np.uint8]) -> GroundingDinoInput:
        """Normalize queries, convert BGR to RGB, and prepare device-ready tensors."""
        if not utils.is_valid_image(frame):
            raise ValueError("Frame must be a non-empty BGR image with shape (H, W, 3)")

        inputs = self._processor(images=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                                 text=self._prompt,
                                 return_tensors="pt",
                                 return_offsets_mapping=True,
                                 ).to(self.device, self._dtype)

        offsets = inputs.pop("offset_mapping")[0]
        return GroundingDinoInput(inputs=dict(inputs),
                                  offsets=offsets,
                                  labels=self._queried_classes,
                                  image_size=(frame.shape[0], frame.shape[1]))

    def postprocess(self, output: GroundingDinoObjectDetectionOutput,
                    prepared: GroundingDinoInput) -> utils.DetectionResult:
        """Select the top class per box, then canonicalize labels and apply class-aware NMS."""

        if self._label_config.fuzzy_match:
            boxes, scores, labels = utils.get_detection_labels_from_top_words(output.logits[0],
                                                                             output.pred_boxes[0],
                                                                             prepared.offsets,
                                                                             prepared.labels,
                                                                             prepared.image_size,
                                                                             self._det_threshold,
                                                                             prompt=self._prompt,
                                                                             top_k=2)

        else:
            boxes, scores, labels = utils.get_detection_labels_with_max_confidences(output.logits[0],
                                                                                    output.pred_boxes[0],
                                                                                    prepared.offsets,
                                                                                    prepared.labels,
                                                                                    prepared.image_size,
                                                                                    self._det_threshold,
                                                                                    top_k=1)
        detections = utils.DetectionResult(boxes, scores, labels)

        if self._label_config.fuzzy_match:
            detections = self.prune_detections_with_spurious_labels(detections)

        return utils.class_aware_nms(detections, self._nms_iou_threshold, self._canonical_classes)
