# SPDX-License-Identifier: Apache-2.0
import msgpack
import numpy as np
import pytest
from websockets.asyncio.server import ServerConnection, serve

from benchmarks.eval import miburi_gesture_session
from sglang_omni.models.personaplex.architecture import SAMPLES_PER_FRAME
from sglang_omni.pipeline.sessions import check_timing
from sglang_omni.proto.session import TimedChunk


async def run_against_session_endpoint(
    rejected_once: set[int],
) -> tuple[list[TimedChunk], int]:
    accepted: list[TimedChunk] = []
    pending_rejections = set(rejected_once)

    async def receive(socket: ServerConnection) -> None:
        modality_end_ms: dict[str, float] = {}
        async for frame in socket:
            message = msgpack.unpackb(frame, raw=False)
            if message["op"] == "open":
                await socket.send(msgpack.packb({"op": "opened"}))
            elif message["op"] == "append":
                chunk = TimedChunk.from_dict(message["chunk"])
                if chunk.seq in pending_rejections:
                    pending_rejections.remove(chunk.seq)
                    await socket.send(
                        msgpack.packb({"op": "rejected", "seq": chunk.seq})
                    )
                    continue
                else:
                    assert chunk.seq == len(accepted)
                check_timing(chunk, modality_end_ms)
                modality_end_ms[chunk.modality] = chunk.t_start_ms + chunk.duration_ms
                accepted.append(chunk)
                await socket.send(msgpack.packb({"op": "accepted", "seq": chunk.seq}))
                if chunk.eos:
                    await socket.send(
                        msgpack.packb(
                            {"op": "output", "chunk": {"eos": True, "format": "test"}}
                        )
                    )
                else:
                    pass
            else:
                assert message["op"] == "close"
                await socket.send(msgpack.packb({"op": "closed"}))
                return

    async with serve(receive, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        _, rejected_appends = await miburi_gesture_session.run(
            f"ws://127.0.0.1:{port}",
            np.zeros(40 * SAMPLES_PER_FRAME, dtype=np.float32),
            {},
            "test",
        )
    return accepted, rejected_appends


@pytest.mark.asyncio
async def test_caller_unit_timestamps_remain_contiguous() -> None:
    accepted, rejected_appends = await run_against_session_endpoint(set())
    assert rejected_appends == 0
    assert len(accepted) == 41
    assert accepted[-1].eos
    assert accepted[-1].t_start_ms == 3200


@pytest.mark.asyncio
async def test_a_unit_the_server_rejects_is_sent_again_before_the_next() -> None:
    """A unit the server rejected was skipped, and the next unit's seq ended the Session."""
    accepted, rejected_appends = await run_against_session_endpoint({0, 17})
    assert [chunk.seq for chunk in accepted] == list(range(41))
    assert rejected_appends == 2
