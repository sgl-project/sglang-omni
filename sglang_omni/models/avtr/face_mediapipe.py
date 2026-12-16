# SPDX-License-Identifier: Apache-2.0
"""MediaPipe's BlazeFace detector and face mesh (Apache-2.0), which place the crop LivePortrait's landmark model reads."""

from __future__ import annotations

import itertools
import math
import zipfile

import numpy as np
from ai_edge_litert.interpreter import Interpreter
from huggingface_hub import hf_hub_download

from sglang_omni.models.avtr.image_ops import transform_points, warp_affine
from sglang_omni.models.avtr.renderer import (
    DITTO_REPO,
    DITTO_REVISION,
    FRAME_HEIGHT,
    FRAME_WIDTH,
)

FACE_LANDMARKER_FILE = "ditto_pytorch/aux_models/face_landmarker.task"
# Note (Junnan Li): MediaPipe's mesh reaches up the forehead, where LivePortrait's landmarks end at the brows, so the crop is taken around the brows and the face's outline from the temples down.
MESH_OUTLINE = [127, 234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152]
MESH_OUTLINE += [377, 400, 378, 379, 365, 397, 288, 361, 323, 454, 356]
MESH_BROWS = [46, 52, 53, 55, 63, 65, 66, 70, 105, 107]
MESH_BROWS += [276, 282, 283, 285, 293, 295, 296, 300, 334, 336]
# Note (Junnan Li): the corners and the middle of the lids of each eye, then the corners of the mouth.
MESH_EYES = ([33, 133, 159, 145], [362, 263, 386, 374])
MESH_LIPS = [61, 291]
DETECTOR_SIZE = 128
# Note (Junnan Li): BlazeFace's anchors: each stride's cells, and the boxes it predicts at each.
DETECTOR_GRIDS = ((16, 2), (8, 6))
DETECTOR_SCORE = 0.5
# Note (Junnan Li): The detector is made for faces near the camera, so one it does not find in the whole frame is looked for in ever smaller squares.
DETECTOR_SIDES = (FRAME_WIDTH, FRAME_HEIGHT, FRAME_HEIGHT // 2, FRAME_HEIGHT // 4)
MESH_SIZE = 256
# Note (Junnan Li): MediaPipe widens the detected box by this before it runs the mesh.
MESH_SCALE = 1.5
MESH_SCORE = 0.5
# Note (Junnan Li): where the eyes and the mouth's corners are among crop_landmarks' points.
EYES = ([0, 1, 2, 3], [4, 5, 6, 7])
LIPS = [8, 9]


def run_model(model: bytes, pixels: np.ndarray) -> dict[str, np.ndarray]:
    interpreter = Interpreter(model_content=model)
    interpreter.allocate_tensors()
    interpreter.set_tensor(
        interpreter.get_input_details()[0]["index"], pixels[None].astype(np.float32)
    )
    interpreter.invoke()
    return {
        output["name"]: interpreter.get_tensor(output["index"])
        for output in interpreter.get_output_details()
    }


def detect_face(model: bytes, picture: np.ndarray, side: int) -> np.ndarray | None:
    """BlazeFace's surest face as [box corner, box corner, right eye, left eye] in picture pixels, looked for in half-overlapping squares of this side."""
    height, width = picture.shape[:2]
    scale = DETECTOR_SIZE / side
    anchors = np.concatenate(
        [
            np.repeat(
                np.stack(np.mgrid[:cells, :cells][::-1], axis=-1).reshape(-1, 2) + 0.5,
                count,
                axis=0,
            )
            / cells
            for cells, count in DETECTOR_GRIDS
        ]
    )
    best_score, face = DETECTOR_SCORE, None
    for corner in itertools.product(
        square_starts(width, side), square_starts(height, side)
    ):
        to_input = np.array(
            [[scale, 0, -corner[0] * scale], [0, scale, -corner[1] * scale], [0, 0, 1]]
        )
        outputs = run_model(
            model, warp_affine(picture, to_input, DETECTOR_SIZE) / 127.5 - 1
        )
        logits = outputs["classificators"][0, :, 0]
        best = logits.argmax()
        score = 1 / (1 + math.exp(-float(logits[best].clip(-100, 100))))
        if score >= best_score:
            best_score = score
            values = outputs["regressors"][0, best].reshape(-1, 2) / DETECTOR_SIZE
            center, half = values[0] + anchors[best], values[1] / 2
            points = [
                center - half,
                center + half,
                values[2] + anchors[best],
                values[3] + anchors[best],
            ]
            face = np.stack(points) * side + corner
        else:
            pass
    return face


def square_starts(length: int, side: int) -> list[float]:
    """Where half-overlapping squares of this side start along the length, or the one start that centers a longer side on it."""
    if side >= length:
        return [(length - side) / 2]
    else:
        count = math.ceil(2 * (length - side) / side) + 1
        return np.linspace(0, length - side, count).tolist()


def face_mesh(picture: np.ndarray) -> np.ndarray:
    """MediaPipe's 478 points of the picture's largest face, in picture pixels."""
    with zipfile.ZipFile(
        hf_hub_download(DITTO_REPO, FACE_LANDMARKER_FILE, revision=DITTO_REVISION)
    ) as models:
        detector = models.read("face_detector.tflite")
        mesh_model = models.read("face_landmarks_detector.tflite")
    # Note (Junnan Li): The mesh also says whether its crop holds a face, so a wrong find sends the search on to smaller squares.
    for side in DETECTOR_SIDES:
        face = detect_face(detector, picture, side)
        if face is None:
            continue
        else:
            low, high, right_eye, left_eye = face
        center_x, center_y = (low + high) / 2
        scale = MESH_SIZE / (max(high - low) * MESH_SCALE)
        angle = math.atan2(*(left_eye - right_eye)[::-1])
        cos, sin = scale * math.cos(angle), scale * math.sin(angle)
        half = MESH_SIZE / 2
        to_crop = np.array(
            [
                [cos, sin, half - cos * center_x - sin * center_y],
                [-sin, cos, half + sin * center_x - cos * center_y],
                [0, 0, 1],
            ]
        )
        outputs = run_model(mesh_model, warp_affine(picture, to_crop, MESH_SIZE) / 255)
        if outputs["Identity_1"].item() >= MESH_SCORE:
            points = outputs["Identity"].reshape(-1, 3)[:, :2]
            return transform_points(points, np.linalg.inv(to_crop))
        else:
            pass
    raise ValueError("no face found in the portrait")


def crop_landmarks(picture: np.ndarray) -> np.ndarray:
    mesh = face_mesh(picture)
    return mesh[[*MESH_EYES[0], *MESH_EYES[1], *MESH_LIPS, *MESH_BROWS, *MESH_OUTLINE]]
