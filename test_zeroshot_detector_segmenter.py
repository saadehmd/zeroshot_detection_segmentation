import argparse
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import torch
from transformers import (
    Sam2ImageProcessor,
    Sam2VideoConfig,
    Sam2VideoModel,
    Sam2VideoProcessor,
    Sam2VideoVideoProcessor,
)

from zeroshot_detector_segmenter import ZeroShotDetectorSegmenter
from zeroshot_tracker import ZeroShotTracker
from utils import DetectionResult


class VideoSkipTests(unittest.TestCase):
    def test_right_arrow_skips_ten_frames_and_handles_eof(self):
        for right_key in (65363, 2555904, 16777236):
            for frame_count in (15, 5):
                with self.subTest(key=right_key, frame_count=frame_count):
                    app = ZeroShotDetectorSegmenter.__new__(ZeroShotDetectorSegmenter)
                    position = 0
                    processed = []
                    capture = MagicMock()

                    def read():
                        nonlocal position
                        if position >= frame_count:
                            return False, None
                        frame = np.full((48, 64, 3), position, dtype=np.uint8)
                        position += 1
                        return True, frame

                    def seek(prop, target):
                        nonlocal position
                        self.assertEqual(prop, cv2.CAP_PROP_POS_FRAMES)
                        position = min(target, frame_count)
                        return True

                    def detect(frame):
                        processed.append(int(frame[0, 0, 0]))
                        return {}, 0.

                    capture.read.side_effect = read
                    capture.set.side_effect = seek
                    capture.get.side_effect = lambda _: float(position)
                    args = argparse.Namespace(video=Path("input.avi"), output_vid=None)
                    with patch.object(cv2, "VideoCapture", return_value=capture), patch.object(
                        app, "detect", side_effect=detect
                    ), patch.object(app, "segment"), patch.object(
                        app, "draw", side_effect=lambda frame, *_: frame
                    ), patch.object(cv2, "namedWindow"), patch.object(
                        cv2, "imshow"
                    ), patch.object(cv2, "waitKeyEx", side_effect=[right_key] + [-1] * 15), patch.object(
                        cv2, "getWindowProperty", return_value=1
                    ), patch.object(cv2, "destroyAllWindows"), patch("detector_gui.isfile", return_value=True):
                        app.main(args)
                    self.assertEqual(processed, [0, 11, 12, 13, 14] if frame_count == 15 else [0])
                    capture.set.assert_called_once_with(cv2.CAP_PROP_POS_FRAMES, 11)
                    capture.grab.assert_not_called()
                    capture.release.assert_called_once()

    def test_quit_keys_stop_without_skipping(self):
        for key in (ord("q"), 27):
            with self.subTest(key=key):
                app = ZeroShotDetectorSegmenter.__new__(ZeroShotDetectorSegmenter)
                capture = MagicMock()
                capture.read.return_value = (True, np.zeros((48, 64, 3), dtype=np.uint8))
                args = argparse.Namespace(video=Path("input.avi"), output_vid=None)
                with patch.object(cv2, "VideoCapture", return_value=capture), patch.object(
                    app, "detect", return_value=({}, 0.)
                ), patch.object(app, "segment"), patch.object(
                    app, "draw", side_effect=lambda frame, *_: frame
                ), patch.object(cv2, "namedWindow"), patch.object(
                    cv2, "imshow"
                ), patch.object(cv2, "waitKeyEx", return_value=key), patch.object(
                    cv2, "destroyAllWindows"
                ):
                    app.main(args)
                self.assertEqual(capture.read.call_count, 1)
                capture.set.assert_not_called()
                capture.release.assert_called_once()


class TrackingTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        classes_file = Path(self.directory.name) / "classes.txt"
        classes_file.write_text("vehicle\ncontainer\n", encoding="utf-8")
        with patch.object(ZeroShotTracker, "initDetector"), patch.object(
            ZeroShotTracker, "initSegmenter"
        ):
            self.app = ZeroShotTracker(classes_file)
        self.app._sam_processor = Sam2VideoProcessor(
            image_processor=Sam2ImageProcessor(
                size={"height": 64, "width": 64}
            ),
            video_processor=Sam2VideoVideoProcessor(),
        )
        self.app._sam_model = MagicMock(
            device=torch.device("cpu"), dtype=torch.float32
        )
        self.app._sam_model.side_effect = self.propagate
        self.frame = np.zeros((64, 64, 3), dtype=np.uint8)
        self.detections = DetectionResult(
            torch.tensor([[2., 4., 20., 24.], [30., 8., 50., 30.]]),
            torch.tensor([0.9, 0.8]),
            ["vehicle", "container"],
        )
        self.empty = DetectionResult(torch.empty(0, 4), torch.empty(0), [])

    @staticmethod
    def propagate(inference_session, frame_idx, frame):
        # Exercise the real session's streamed-frame and prompt bookkeeping.
        if frame_idx:
            assert frame_idx - 1 in inference_session.processed_frames
        else:
            assert inference_session.point_inputs_per_obj[0][0]["point_labels"].reshape(-1).tolist() == [2, 3]
        inference_session.add_new_frame(frame, frame_idx)
        object_ids = list(reversed(inference_session.obj_ids))
        masks = torch.full((len(object_ids), 1, 64, 64), -1.)
        for index, obj_id in enumerate(object_ids):
            x = 5 + obj_id * 20 + frame_idx
            masks[index, 0, 10:20, x:x + 8] = 1
        return SimpleNamespace(
            object_ids=object_ids,
            pred_masks=masks,
            object_score_logits=torch.ones(len(object_ids)),
        )

    def test_propagation_updates_boxes_and_preserves_metadata(self):
        (first, masks), _ = self.app._track(self.frame, self.detections)
        session = self.app._tracking_session
        self.assertEqual(first.labels, ["container", "vehicle"])
        self.assertEqual(first.boxes.tolist(), [[25., 10., 33., 20.], [5., 10., 13., 20.]])
        torch.testing.assert_close(first.scores, torch.tensor([0.8, 0.9]))
        self.assertEqual(masks.shape, (2, 64, 64))
        self.assertEqual(masks.dtype, np.uint8)
        (tracked, _), _ = self.app._track(self.frame)
        self.assertIs(self.app._tracking_session, session)
        self.assertEqual(tracked.boxes[0].tolist(), [26., 10., 34., 20.])
        self.assertEqual(self.app._sam_model.call_count, 2)

    def test_empty_refresh_clears_previous_tracks(self):
        self.app._track(self.frame, self.detections)
        (results, masks), _ = self.app._track(self.frame, self.empty)
        self.assertIsNone(self.app._tracking_session)
        self.assertEqual(results.boxes.shape, (0, 4))
        self.assertEqual(masks.shape, (0, 64, 64))
        self.app._track(self.frame)
        self.assertEqual(self.app._sam_model.call_count, 1)

    def test_refresh_replaces_session(self):
        self.app._track(self.frame, self.detections)
        old_session = self.app._tracking_session
        self.app._track(self.frame, self.detections)
        self.assertIsNot(self.app._tracking_session, old_session)
        self.assertEqual(self.app._tracking_frame_idx, 1)

    def test_invisible_tracks_are_hidden_but_can_return(self):
        normal_output = self.propagate

        def absent(**kwargs):
            output = normal_output(**kwargs)
            output.object_score_logits[0] = -1
            return output

        self.app._sam_model.side_effect = absent
        (results, masks), _ = self.app._track(self.frame, self.detections)
        self.assertEqual(results.labels, ["vehicle"])
        self.assertEqual(len(masks), 1)
        self.app._sam_model.side_effect = normal_output
        (results, masks), _ = self.app._track(self.frame)
        self.assertEqual(len(masks), 2)
        self.assertEqual(results.labels, ["container", "vehicle"])

    def test_empty_mask_is_not_drawn(self):
        def empty_masks(**kwargs):
            output = self.propagate(**kwargs)
            output.pred_masks.fill_(-1)
            return output

        self.app._sam_model.side_effect = empty_masks
        (results, masks), _ = self.app._track(self.frame, self.detections)
        self.assertEqual(results.boxes.shape, (0, 4))
        self.assertEqual(masks.shape, (0, 64, 64))
        np.testing.assert_array_equal(self.app.draw(self.frame, results, masks), self.frame)

    def test_video_detects_periodically_and_refreshes_after_seeking(self):
        source = Path(self.directory.name) / "input.avi"
        output = Path(self.directory.name) / "output.avi"
        writer = cv2.VideoWriter(
            str(source), cv2.VideoWriter_fourcc(*"MJPG"), 12, (64, 64)
        )
        self.assertTrue(writer.isOpened())
        for _ in range(23):
            writer.write(self.frame)
        writer.release()
        args = argparse.Namespace(video=source, output_vid=output)
        detection_frames = []
        displayed_frames = []

        def detect(frame):
            detection_frames.append(len(displayed_frames))
            return self.detections, 0.

        self.app._detector = MagicMock()
        self.app._detector.detect.side_effect = detect
        with patch.object(
            cv2, "namedWindow"
        ), patch.object(
            cv2, "imshow", side_effect=lambda name, frame: displayed_frames.append(frame)
        ), patch.object(cv2, "waitKeyEx", side_effect=[16777236] + [-1] * 22), patch.object(
            cv2, "getWindowProperty", return_value=1
        ), patch.object(cv2, "destroyAllWindows"):
            self.app.main(args)
        self.assertEqual(detection_frames, [0, 1, 10])  # Source frames 0, 11, and 20.
        self.assertEqual(len(displayed_frames), 13)
        self.assertEqual(self.app._sam_model.call_count, 13)
        self.assertIsNone(self.app._tracking_session)
        saved = cv2.VideoCapture(str(output))
        try:
            self.assertEqual(int(saved.get(cv2.CAP_PROP_FRAME_COUNT)), 13)
            self.assertEqual(saved.get(cv2.CAP_PROP_FPS), 12)
            self.assertTrue(saved.read()[0])
        finally:
            saved.release()

    def test_real_sam2_temporal_memory_without_pretrained_weights(self):
        old_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        self.addCleanup(torch.set_num_threads, old_threads)
        config = Sam2VideoConfig(
            image_size=64,
            memory_attention_rope_feat_sizes=[4, 4],
            memory_attention_num_layers=1,
        )
        config.prompt_encoder_config.image_size = 64
        vision = config.vision_config
        vision.backbone_feature_sizes = [[16, 16], [8, 8], [4, 4]]
        vision.backbone_channel_list = [256, 128, 64, 32]
        backbone = vision.backbone_config
        backbone.image_size = [64, 64]
        backbone.hidden_size = 32
        backbone.embed_dim_per_stage = [32, 64, 128, 256]
        backbone.blocks_per_stage = [1, 1, 1, 1]
        backbone.global_attention_blocks = []
        backbone.window_size_per_stage = [4, 4, 4, 4]
        self.app._sam_model = Sam2VideoModel(config).eval()
        for index in range(3):
            (results, masks), _ = self.app._track(
                self.frame, self.detections if index == 0 else None
            )
            self.assertEqual(masks.shape[1:], (64, 64))
            self.assertEqual(len(results.boxes), len(masks))
        self.assertEqual(self.app._tracking_frame_idx, 3)


if __name__ == "__main__":
    unittest.main()
