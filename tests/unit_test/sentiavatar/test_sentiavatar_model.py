# SPDX-License-Identifier: Apache-2.0

import hashlib
import io

import numpy as np
import pytest
import torch

from sglang_omni.models.sentiavatar import assets, planner
from sglang_omni.models.sentiavatar.codecs import NUM_CODES, BodyCodec
from sglang_omni.models.sentiavatar.formats import JOINTS
from sglang_omni.models.sentiavatar.infill import AudioMotionTransformer
from sglang_omni.models.sentiavatar.motion import sixd_to_quaternion, to_bvh_rotations
from sglang_omni.models.sentiavatar.planner import (
    MotionPlanner,
    PlannerSampling,
    parse_plan,
    plan_prompt,
)

IDENTITY = (1.0, 0.0, 0.0, 0.0)
STOP_TOKENS = {"<|im_end|>": 90, "<|endoftext|>": 91}


def npy(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, array)
    return buffer.getvalue()


@pytest.fixture
def mean_file(monkeypatch, tmp_path):
    """The release's mean.npy as the pinned content, with an empty cache and the downloads it served."""
    content = npy(np.arange(3, dtype=np.float32))
    downloads: list[str] = []
    served = {"content": content}

    def urlopen(url: str, timeout: float) -> io.BytesIO:
        downloads.append(url)
        return io.BytesIO(served["content"])

    monkeypatch.setattr(assets, "META_CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(assets.urllib.request, "urlopen", urlopen)
    monkeypatch.setitem(
        assets.META_SHA256, assets.MEAN_FILE, hashlib.sha256(content).hexdigest()
    )
    return content, downloads, served


def test_a_release_file_downloads_once_at_the_pinned_commit(mean_file):
    content, downloads, _ = mean_file
    for _ in range(2):
        assert assets.release_file(assets.MEAN_FILE, None).getvalue() == content
    assert downloads == [f"{assets.META_URL}/{assets.MEAN_FILE}"]
    assert assets.META_REVISION in assets.META_URL


def test_a_release_file_of_other_content_is_refused_and_not_cached(mean_file, tmp_path):
    _, downloads, served = mean_file
    served["content"] = b"<html>rate limited</html>"
    for _ in range(2):
        with pytest.raises(ValueError, match="sha256"):
            assets.release_file(assets.MEAN_FILE, None)
    assert len(downloads) == 2
    copy = tmp_path / "meta" / assets.MEAN_FILE
    copy.parent.mkdir(parents=True)
    copy.write_bytes(b"another file")
    with pytest.raises(ValueError, match="sha256"):
        assets.release_file(assets.MEAN_FILE, str(tmp_path / "meta"))


def test_a_meta_dir_without_a_release_file_fails_without_a_download(
    mean_file, tmp_path
):
    _, downloads, _ = mean_file
    with pytest.raises(FileNotFoundError):
        assets.release_file(assets.MEAN_FILE, str(tmp_path))
    assert downloads == []


def test_the_planner_reads_every_fourth_audio_token_and_its_last_plan_section():
    assert plan_prompt("动作：点头", list(range(9))) == (
        "Human: 动作：点头[audio_0][audio_4][audio_8]<|im_end|>\nAssistant:"
    )
    text = (
        "[len_9][step_1][res_1_99] [step_4] [res_1_5][res_2_6][res_3_7][res_4_8]"
        "[res_1_9][res_2_10][res_3_11][res_4_12][res_1_13]"
    )
    assert parse_plan(text) == [[5, 6, 7, 8], [9, 10, 11, 12]]


class FakeTokenizer:
    def convert_tokens_to_ids(self, token: str) -> int:
        return STOP_TOKENS[token]

    def __call__(self, text: str, add_special_tokens: bool):
        return type("Encoding", (), {"input_ids": [1, 2, 3]})()

    def decode(self, token_ids: list[int], skip_special_tokens: bool) -> str:
        return "".join(f"[res_{q}_{token_ids[q - 1]}]" for q in range(1, 5))


class FakeEngine:
    def __init__(self, **kwargs: object) -> None:
        self.kwargs = kwargs
        self.requests: list[dict[str, object]] = []
        self.finish_reason = "stop"

    def generate(
        self, input_ids: list[int], sampling_params: dict[str, object]
    ) -> dict[str, object]:
        self.requests.append(sampling_params)
        return {
            "output_ids": [4, 5, 6, 7, STOP_TOKENS["<|im_end|>"]],
            "meta_info": {"finish_reason": {"type": self.finish_reason}},
        }


def planner_with(monkeypatch, **options: object) -> MotionPlanner:
    monkeypatch.setattr(planner, "Engine", FakeEngine)
    monkeypatch.setattr(
        planner.AutoTokenizer, "from_pretrained", lambda path: FakeTokenizer()
    )
    settings = {"server_args_overrides": None, "total_gpu_memory_fraction": None}
    return MotionPlanner(
        "llm",
        gpu_id=1,
        sampling=PlannerSampling(temperature=0.2, top_p=0.2),
        **{**settings, **options},
    )


def test_a_plan_samples_by_its_seed_and_none_of_the_checkpoints_sampling_defaults(
    monkeypatch,
):
    motion_planner = planner_with(monkeypatch)
    assert motion_planner.plan("动作：说话", [0], seed=7) == [[4, 5, 6, 7]]
    (params,) = motion_planner.engine.requests
    assert params["sampling_seed"] == 7
    assert (params["temperature"], params["top_p"]) == (0.2, 0.2)
    assert (params["top_k"], params["repetition_penalty"]) == (-1, 1.0)
    assert params["stop_token_ids"] == [90, 91]


def test_an_aborted_plan_fails_instead_of_reading_as_one_without_keyframes(
    monkeypatch,
):
    motion_planner = planner_with(monkeypatch)
    motion_planner.engine.finish_reason = "abort"
    with pytest.raises(RuntimeError, match="abort"):
        motion_planner.plan("动作：说话", [0], seed=7)


def test_the_planners_engine_takes_the_stage_budget_and_the_engine_options(
    monkeypatch,
):
    default = planner_with(monkeypatch).engine.kwargs
    assert (default["base_gpu_id"], default["mem_fraction_static"]) == (1, 0.2)
    budgeted = planner_with(monkeypatch, total_gpu_memory_fraction=0.1).engine.kwargs
    assert budgeted["mem_fraction_static"] == 0.1
    overridden = planner_with(
        monkeypatch, server_args_overrides={"mem_fraction_static": 0.05}
    ).engine.kwargs
    assert overridden["mem_fraction_static"] == 0.05


def test_the_rest_pose_reaches_the_bvh_as_identity_joints_and_a_pelvis_turned_from_z_up_to_y_up():
    """A swapped quaternion layout once stored (z, w, x, y) in the bvh_motion rows."""
    rotations = to_bvh_rotations(torch.tensor(IDENTITY).repeat(2, len(JOINTS), 1))
    pelvis = JOINTS.index("pelvis")
    expected = torch.tensor(IDENTITY).repeat(2, len(JOINTS), 1)
    expected[:, pelvis] = torch.tensor((0.7071, -0.7071, 0.0, 0.0))
    assert torch.allclose(rotations, expected)


def test_a_6d_rotation_comes_back_as_the_quaternion_of_its_matrix():
    torch.manual_seed(0)
    quaternions = torch.nn.functional.normalize(
        torch.randn(256, 4, dtype=torch.float64), dim=-1
    )
    w, x, y, z = quaternions.unbind(-1)
    matrix = torch.stack(
        [
            1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
        ],
        dim=-1,
    ).view(-1, 3, 3)  # fmt: skip
    sixd = torch.cat([matrix[..., 0], matrix[..., 1]], dim=-1)
    recovered = sixd_to_quaternion(sixd)
    assert torch.allclose(
        (recovered * quaternions).sum(-1).abs(),
        torch.ones(256, dtype=torch.float64),
        atol=1e-4,
    )


def release_infill(
    model: AudioMotionTransformer,
    keyframes: list[list[int]],
    audio_features: torch.Tensor,
    steps: int,
) -> list[list[int]]:
    """The release's infill: one window at a time, its masked positions filled in order of their highest logit."""
    offsets = [model.codebook_size * q for q in range(4)]
    output = []
    for i in range(len(keyframes) - 1):
        ids = [keyframes[i][q] + offsets[q] for q in range(4)] + [
            model.mask_token_id
        ] * 12
        ids += [keyframes[i + 1][q] + offsets[q] for q in range(4)]
        ids = torch.tensor([ids])
        rows = [min(4 * i + k, audio_features.shape[0] - 1) for k in range(5)]
        audio = audio_features[rows][None]
        remaining = [p for p in range(20) if ids[0, p] == model.mask_token_id]
        for step in range(steps):
            scores, predictions = model(ids, audio).max(dim=-1)
            ranked = sorted(remaining, key=lambda p: scores[0, p].item(), reverse=True)
            fill = ranked if step == steps - 1 else ranked[: max(1, 12 // steps)]
            for p in fill:
                ids[0, p] = predictions[0, p]
                remaining.remove(p)
        frames = [
            [int(ids[0, f * 4 + q]) - offsets[q] for q in range(4)] for f in range(5)
        ]
        output += frames if i == 0 else frames[1:]
    return output


def small_infill_model() -> AudioMotionTransformer:
    torch.manual_seed(0)
    return (
        AudioMotionTransformer(
            {
                "hidden_size": 32,
                "vocab_size": 2049,
                "codebook_size": 512,
                "num_tokens_per_frame": 4,
                "audio_feat_dim": 16,
                "max_position_embeddings": 32,
                "num_heads": 4,
                "intermediate_size": 64,
                "hidden_act": "gelu",
                "num_layers": 2,
                "rms_norm_eps": 1e-6,
            }
        )
        .double()
        .eval()
    )


def test_the_batched_infill_equals_the_release_window_by_window():
    model = small_infill_model()
    keyframes = torch.randint(0, 512, (5, 4)).tolist()
    audio_features = torch.randn(18, 16, dtype=torch.float64)
    dense = model.infill(torch.tensor(keyframes), audio_features, steps=6)
    assert dense.tolist() == release_infill(model, keyframes, audio_features, 6)


def test_a_code_outside_its_codebook_reads_the_nearest_one_instead_of_failing():
    """On a GPU an index outside the table ends the CUDA context of every Session of the stage."""
    model = small_infill_model()
    audio_features = torch.randn(5, 16, dtype=torch.float64)
    outside = torch.tensor([[0, 0, 0, 600], [1, 2, 3, 4]])
    inside = torch.tensor([[0, 0, 0, 511], [1, 2, 3, 4]])
    assert torch.equal(
        model.infill(outside, audio_features, 6),
        model.infill(inside, audio_features, 6),
    )
    codec = BodyCodec()
    codec.codebooks.normal_()
    codec.decoder.model = torch.nn.Identity()
    assert torch.equal(
        codec.decode(torch.tensor([[-3, 0, NUM_CODES, 9]])),
        codec.decode(torch.tensor([[0, 0, NUM_CODES - 1, 9]])),
    )
