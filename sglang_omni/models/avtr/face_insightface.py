# SPDX-License-Identifier: Apache-2.0 AND MIT
# SCRFD and 2d106det decoding adapted from deepinsight/insightface (MIT code; its pretrained models, which this downloads, are for non-commercial research only).
"""The InsightFace detector and landmarks the authors' preparation uses, which place the crop LivePortrait's landmark model reads."""

from __future__ import annotations

import numpy as np
import onnxruntime
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

from sglang_omni.models.avtr.image_ops import transform_points, warp_affine
from sglang_omni.models.avtr.node import DITTO_REPO, DITTO_REVISION

DETECTOR_FILE = "ditto_onnx/insightface_det.onnx"
LANDMARK106_FILE = "ditto_onnx/landmark106.onnx"
DETECTOR_SIZE = 512
DETECTOR_STRIDES = (8, 16, 32)
DETECTOR_ANCHORS = 2
DETECTOR_SCORE = 0.5
DETECTOR_NMS = 0.4
LANDMARK106_SIZE = 192
EYES = ([33, 35, 40, 39], [87, 89, 94, 93])
LIPS = [52, 61]


def detect_face(
    session: onnxruntime.InferenceSession, picture: np.ndarray
) -> np.ndarray:
    """The largest face SCRFD finds, x1, y1, x2, y2 in picture pixels."""
    height, width = picture.shape[:2]
    if height / width > 1:
        new_height, new_width = DETECTOR_SIZE, int(DETECTOR_SIZE / (height / width))
    else:
        new_height, new_width = int(DETECTOR_SIZE * (height / width)), DETECTOR_SIZE
    detector_scale = new_height / height
    canvas = np.zeros((DETECTOR_SIZE, DETECTOR_SIZE, 3), dtype=np.float32)
    canvas[:new_height, :new_width] = (
        F.interpolate(
            torch.from_numpy(np.ascontiguousarray(picture)).permute(2, 0, 1)[None],
            size=(new_height, new_width),
            mode="bilinear",
            align_corners=False,
        )[0]
        .permute(1, 2, 0)
        .numpy()
    )
    blob = ((canvas[..., ::-1] - 127.5) / 128).transpose(2, 0, 1)[None]
    outputs = session.run(
        None, {session.get_inputs()[0].name: np.ascontiguousarray(blob)}
    )
    boxes, scores = [], []
    for level, stride in enumerate(DETECTOR_STRIDES):
        level_scores = outputs[level].reshape(-1)
        distances = outputs[level + len(DETECTOR_STRIDES)].reshape(-1, 4) * stride
        rows, cols = DETECTOR_SIZE // stride, DETECTOR_SIZE // stride
        centers = (
            np.stack(np.mgrid[:rows, :cols][::-1], axis=-1).astype(np.float32) * stride
        )
        centers = np.repeat(centers.reshape(-1, 2), DETECTOR_ANCHORS, axis=0)
        kept = level_scores >= DETECTOR_SCORE
        boxes.append(
            np.concatenate(
                [centers - distances[:, :2], centers + distances[:, 2:]], axis=1
            )[kept]
        )
        scores.append(level_scores[kept])
    boxes = np.concatenate(boxes) / detector_scale
    scores = np.concatenate(scores)
    if not len(scores):
        raise ValueError("no face found in the portrait")
    else:
        order = scores.argsort()[::-1]
    areas = (boxes[:, 2] - boxes[:, 0] + 1) * (boxes[:, 3] - boxes[:, 1] + 1)
    kept = []
    while order.size:
        best, rest = order[0], order[1:]
        kept.append(best)
        overlap = np.maximum(
            0,
            np.minimum(boxes[best, 2], boxes[rest, 2])
            - np.maximum(boxes[best, 0], boxes[rest, 0])
            + 1,
        ) * np.maximum(
            0,
            np.minimum(boxes[best, 3], boxes[rest, 3])
            - np.maximum(boxes[best, 1], boxes[rest, 1])
            + 1,
        )
        order = rest[overlap / (areas[best] + areas[rest] - overlap) <= DETECTOR_NMS]
    faces = boxes[kept]
    return faces[np.argmax((faces[:, 2] - faces[:, 0]) * (faces[:, 3] - faces[:, 1]))]


def landmarks106(
    session: onnxruntime.InferenceSession, picture: np.ndarray, box: np.ndarray
) -> np.ndarray:
    center = (box[:2] + box[2:]) / 2
    scale = LANDMARK106_SIZE / (max(box[2] - box[0], box[3] - box[1]) * 1.5)
    half = LANDMARK106_SIZE / 2
    matrix = np.array(
        [
            [scale, 0, half - center[0] * scale],
            [0, scale, half - center[1] * scale],
            [0, 0, 1],
        ]
    )
    crop = warp_affine(picture, matrix, LANDMARK106_SIZE)
    blob = crop[..., ::-1].astype(np.float32).transpose(2, 0, 1)[None]
    output = session.run(
        None, {session.get_inputs()[0].name: np.ascontiguousarray(blob)}
    )[0]
    points = (output.reshape(-1, 2) + 1) * (LANDMARK106_SIZE // 2)
    return transform_points(points, np.linalg.inv(matrix))


def crop_landmarks(picture: np.ndarray) -> np.ndarray:
    detector, landmarker = (
        onnxruntime.InferenceSession(
            hf_hub_download(DITTO_REPO, file, revision=DITTO_REVISION),
            providers=["CPUExecutionProvider"],
        )
        for file in (DETECTOR_FILE, LANDMARK106_FILE)
    )
    return landmarks106(landmarker, picture, detect_face(detector, picture))
