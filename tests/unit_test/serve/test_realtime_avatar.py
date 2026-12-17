# SPDX-License-Identifier: Apache-2.0
"""A Session's avatar over /v1/realtime: refused unless a node renders by it, fixed once the Session opens, forwarded to the Session with its picture as bytes."""

import asyncio
import base64
import io
import threading
from dataclasses import dataclass, replace

import numpy as np
import pytest
from PIL import Image

from sglang_omni.models.speech_video_common.session import SessionSettings
from sglang_omni.proto.avatar import MAX_AVATAR_IMAGE_BYTES
from sglang_omni.proto.request import OmniRequest
from sglang_omni.proto.streams import PluginPort
from sglang_omni.serve.realtime.negotiation import SessionNegotiation
from sglang_omni.serve.realtime.runtime import SessionRuntime
from sglang_omni.serve.realtime.schema import (
    GrantedCapabilities,
    SessionConfiguration,
    SessionState,
)
from sglang_omni.serve.realtime.session_bridge import capabilities_of
from sglang_omni.serve.realtime.types import Capabilities, ProtocolError, RuntimeLimits
from tests.unit_test.fixtures.realtime_fakes import ScriptedAdapter
from tests.unit_test.fixtures.session_client import PORTS
from tests.unit_test.fixtures.session_outputs import WAIT_S
from tests.unit_test.serve.test_realtime_duplex_session import (
    build_test_client,
    send_event,
)
from tests.unit_test.serve.test_session_bridge import CONFIG, Harness

AVATAR = Capabilities(avatar_settings=("image", "prompt", "seed"))


def picture(image_format: str, size: int = 8) -> bytes:
    output = io.BytesIO()
    Image.new("RGB", (size, size), "red").save(output, format=image_format)
    return output.getvalue()


def cut_short_picture() -> bytes:
    """A JPEG whose header reads and whose pixel data ends halfway."""
    noise = np.random.default_rng(0).integers(0, 256, (256, 256, 3), dtype=np.uint8)
    whole = io.BytesIO()
    Image.fromarray(noise).save(whole, format="JPEG", quality=95)
    return whole.getvalue()[: whole.tell() // 2]


def encode(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def negotiation(capabilities: Capabilities = AVATAR) -> SessionNegotiation:
    return SessionNegotiation(
        model="test", capabilities=capabilities, limits=RuntimeLimits()
    )


@pytest.mark.parametrize(
    ("media_type", "data", "expected"),
    [
        pytest.param("image/png", encode(picture("PNG")), picture("PNG"), id="png"),
        pytest.param("image/jpeg", encode(picture("JPEG")), picture("JPEG"), id="jpeg"),
        pytest.param("image/png", "%%%%", None, id="not_base64"),
        pytest.param("image/png", encode(b"not a picture"), None, id="not_a_picture"),
        pytest.param("image/png", encode(picture("GIF")), None, id="gif"),
        pytest.param("image/jpeg", encode(cut_short_picture()), None, id="cut_short"),
        pytest.param(
            "image/png",
            encode(picture("PNG") + bytes(MAX_AVATAR_IMAGE_BYTES)),
            None,
            id="over_byte_limit",
        ),
        pytest.param("image/gif", encode(picture("PNG")), None, id="media_type"),
        pytest.param("image/jpeg", encode(picture("PNG")), None, id="png_named_jpeg"),
    ],
)
def test_an_avatar_picture_is_a_png_or_jpeg_within_the_byte_limit(
    media_type: str, data: str, expected: bytes | None
) -> None:
    patch = {"sglang": {"avatar": {"image": {"media_type": media_type, "data": data}}}}
    if expected is None:
        with pytest.raises(ProtocolError) as error:
            negotiation().negotiate({}, "CREATED", patch)
        assert error.value.code == "invalid_request"
    else:
        config, _ = negotiation().negotiate({}, "CREATED", patch)
        assert config["sglang"]["avatar"]["image"].data == expected


@dataclass(kw_only=True)
class HeldNegotiation(SessionNegotiation):
    """A negotiation that waits, in the thread that runs it, until the test lets it go."""

    is_released: threading.Event

    def negotiate(
        self, current: SessionConfiguration, state: SessionState, patch: object
    ) -> tuple[SessionConfiguration, GrantedCapabilities]:
        assert self.is_released.wait(WAIT_S)
        return super().negotiate(current, state, patch)


@pytest.mark.asyncio
async def test_a_session_update_is_checked_off_the_event_loop() -> None:
    """The event loop runs on while a session.update is checked, so it lets go a check that waits for it, and the refusal still reaches the update."""
    runtime = SessionRuntime("test", AVATAR, ScriptedAdapter, RuntimeLimits())
    runtime.negotiation = HeldNegotiation(
        model="test",
        capabilities=AVATAR,
        limits=RuntimeLimits(),
        is_released=threading.Event(),
    )
    image = {"media_type": "image/jpeg", "data": encode(cut_short_picture())}
    update = asyncio.create_task(
        runtime.update({"sglang": {"avatar": {"image": image}}}, "event")
    )
    await asyncio.sleep(0)
    runtime.negotiation.is_released.set()
    with pytest.raises(ProtocolError) as error:
        await update
    assert error.value.code == "invalid_request"
    assert runtime.state == "CREATED"


def test_a_deployment_refuses_the_avatar_fields_its_nodes_do_not_render_by() -> None:
    seed_only = negotiation(Capabilities(avatar_settings=("seed",)))
    config, granted = seed_only.negotiate(
        {}, "CREATED", {"sglang": {"avatar": {"seed": 7}}}
    )
    assert config["sglang"]["avatar"] == {"seed": 7}
    assert granted["avatar_settings"] == ["seed"]
    with pytest.raises(ProtocolError) as error:
        seed_only.negotiate(
            {}, "CREATED", {"sglang": {"avatar": {"seed": 7, "prompt": "smile"}}}
        )
    assert (error.value.code, error.value.param) == (
        "not_applicable",
        "session.sglang.avatar",
    )
    with pytest.raises(ProtocolError) as error:
        negotiation(Capabilities()).negotiate(
            {}, "CREATED", {"sglang": {"avatar": {"seed": 7}}}
        )
    assert error.value.code == "not_applicable"
    assert "avatar_settings" not in Capabilities().to_granted_capabilities()


@pytest.mark.parametrize(
    "avatar",
    [
        pytest.param({"seed": 2**64}, id="seed_past_generator_range"),
        pytest.param({"prompt": "a" * 2001}, id="prompt_too_long"),
    ],
)
def test_an_avatar_seed_or_prompt_past_its_bound_is_refused(avatar) -> None:
    """A seed the noise generator cannot take and a prompt longer than the encoder reads are refused at session.update."""
    with pytest.raises(ProtocolError) as error:
        negotiation().negotiate({}, "CREATED", {"sglang": {"avatar": avatar}})
    assert error.value.code == "invalid_request"


def test_an_avatar_is_fixed_once_the_session_opens() -> None:
    config, _ = negotiation().negotiate(
        {}, "CREATED", {"sglang": {"avatar": {"prompt": "smile"}}}
    )
    with pytest.raises(ProtocolError) as error:
        negotiation().negotiate(config, "OPEN", {"sglang": {"avatar": {"seed": 1}}})
    assert error.value.code == "invalid_state"


def test_a_session_honours_the_avatar_fields_any_of_its_plugin_ports_declares() -> None:
    video = PluginPort("video", "jpeg_frame", {"avatar_settings": ["image", "seed"]})
    other = PluginPort("video", "other_frame", {"avatar_settings": ["prompt", "seed"]})
    assert capabilities_of(PORTS).avatar_settings == ()
    assert capabilities_of(
        replace(PORTS, plugin_output=(video, other))
    ).avatar_settings == ("image", "prompt", "seed")


@pytest.mark.asyncio
async def test_a_sessions_avatar_reaches_it_with_its_picture_as_bytes_of_its_media_type() -> (
    None
):
    config, _ = negotiation().negotiate(
        dict(CONFIG),
        "CREATED",
        {
            "sglang": {
                "avatar": {
                    "image": {
                        "media_type": "image/png",
                        "data": encode(picture("PNG")),
                    },
                    "prompt": "smile",
                    "seed": 7,
                }
            }
        },
    )
    harness = Harness()
    await harness.open(config)
    assert harness.client.opened[0][0].params["avatar"] == {
        "image": {"media_type": "image/png", "data": picture("PNG")},
        "prompt": "smile",
        "seed": 7,
    }
    await harness.bridge.close()


def test_an_avatar_picture_is_never_echoed() -> None:
    avatar = {
        "image": {"media_type": "image/png", "data": encode(picture("PNG", 512))},
        "prompt": "smile",
    }
    with build_test_client(ScriptedAdapter(), capabilities=AVATAR).websocket_connect(
        "/v1/realtime"
    ) as websocket:
        websocket.receive_json()
        send_event(websocket, "session.update", session={"sglang": {"avatar": avatar}})
        updated = websocket.receive_json()
    assert updated["type"] == "session.updated"
    assert updated["session"]["sglang"]["avatar"] == {"prompt": "smile"}


@pytest.mark.parametrize(
    "avatar",
    [
        {"guidance": {"own_speech": -1.0}},
        {"guidance": {"lips": 1.0}},
        {"noise": {"truncation": 0.0}},
        {"noise": {"alpha": float("inf")}},
        {"guidance": {"own_speech": True}},
        {"noise": {"alpha": "2"}},
        {"portrait": 3},
    ],
)
def test_an_avatar_number_or_name_out_of_its_range_is_refused_on_both_protocols(
    avatar,
) -> None:
    settings = ("guidance", "noise", "portrait")
    with pytest.raises(ProtocolError):
        negotiation(Capabilities(avatar_settings=settings)).negotiate(
            {}, "CREATED", {"sglang": {"avatar": avatar}}
        )
    with pytest.raises(ValueError, match="avatar"):
        SessionSettings.from_request(
            OmniRequest(None, params={"avatar": avatar}), settings
        )


def test_a_whole_number_is_an_avatar_number_on_both_protocols() -> None:
    avatar = {"guidance": {"identity": 3}, "noise": {"alpha": 2}}
    settings = ("guidance", "noise")
    negotiation(Capabilities(avatar_settings=settings)).negotiate(
        {}, "CREATED", {"sglang": {"avatar": avatar}}
    )
    opened = SessionSettings.from_request(
        OmniRequest(None, params={"avatar": avatar}), settings
    )
    assert (opened.guidance, opened.noise) == ({"identity": 3.0}, {"alpha": 2.0})


@pytest.mark.parametrize("setting", ["portrait", "background"])
def test_a_portrait_or_background_no_port_offers_is_an_invalid_request(
    setting,
) -> None:
    """A name the stage was not started with is the client's mistake, refused before the Session opens."""
    port = PluginPort(
        "video", "jpeg_frame", {"portraits": ["maria"], "backgrounds": ["office"]}
    )
    capabilities = Capabilities(
        avatar_settings=("portrait", "background"), plugin_output_ports=(port,)
    )
    offered = {"portrait": "maria", "background": "office"}
    negotiation(capabilities).negotiate({}, "CREATED", {"sglang": {"avatar": offered}})
    with pytest.raises(ProtocolError) as refused:
        negotiation(capabilities).negotiate(
            {}, "CREATED", {"sglang": {"avatar": {**offered, setting: "beach"}}}
        )
    assert (refused.value.code, refused.value.param) == (
        "invalid_request",
        f"session.sglang.avatar.{setting}",
    )
