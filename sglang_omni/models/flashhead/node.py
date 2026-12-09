# SPDX-License-Identifier: Apache-2.0
FPS = 25
VIDEO_SIZE = 512
# Note (Junnan Li): The Lite release generates 33 frames at a time, the first 9 of them the previous chunk's last frames.
GENERATED_FRAMES = 33
MOTION_FRAMES = 9
CHUNK_FRAMES = GENERATED_FRAMES - MOTION_FRAMES
CHUNK_MS = CHUNK_FRAMES * 1000 / FPS
# Note (Junnan Li): FlashHead's streaming mode reads no speech past a chunk's last frame.
LOOKAHEAD_MS = 0.0
