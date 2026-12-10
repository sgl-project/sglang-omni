# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

FPS = 20
CHUNK_FRAMES = 32
# Note (Junnan Li): A frame's speech features reach two frames to each side, so a chunk's window reads two frames past its end.
LOOKAHEAD_FRAMES = 2
