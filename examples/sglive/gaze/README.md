# Gaze hints for macOS desktop voice requests

Use the camera to help SGLive resolve “here” or “the one I was looking at before”. Gaze is approximate. It does not move the mouse or confirm an action.

## Voxt on macOS

In a Voxt build that bundles the companion, select **Settings → Experiments → Gaze hints for SGLive** (设置 → 实验 → SGLive 视线定位). The switch is off by default. Changing it closes an open SGLive bar. Open SGLive to start the camera and allow access when macOS asks. Closing the bar also stops the companion.

The panel hides during tracking. Click **视线** in the menu bar to stop the camera and reopen the controls.

On first use, follow seven targets and two validation points. Only a successful calibration is saved. The app keeps one local mapping for your camera, primary display, resolution and rotation. It does not store frames, eye samples or gaze history. With the same setup the next launch reuses that mapping without asking you to follow dots. A different setup requires calibration. Select 重新校准 on the panel and start the camera again if you change seats or notice a consistent offset. This clears the old mapping before collecting a new one.

## Standalone gateway

1. On a Mac with Xcode command line tools, run `./build.sh` in this directory. The script builds and signs a local app and runs synthetic checks without opening the camera.
2. Add `--gaze` to the usual SGLive `--desktop` command. The gateway skips gaze by default.
3. Run `open Gaze.app`. Choose 开启相机 (enable camera) and allow camera access. Keep your head still, follow the calibration targets, and wait for the validation points. Use 重新校准 to repeat. Use 显示注视区域 to show or hide the estimated position.
4. On the primary display, look steadily at one item and then another in the same window. While looking at the second item, ask “How does this compare with the previous one?” Check that the answer identifies both in the right order. Try widely separated items first.
5. Choose 关闭相机 or quit Gaze to stop sharing. Hiding the indicator leaves sharing on.

## Data and limitations

After calibration the app serves the current and previous stable locations and their ages on a local Unix socket. Other processes running as the same user can read these values. The camera frames stay in memory on the Mac. Positions are normalized to the primary display, starting at its top left. A fixation needs at least four samples over 250 ms. The current point expires after 1.5 s and the previous point after 8 s.

The gateway samples before speech transcription. Only a visual request for the original foreground target can include the hint. The configured vision service may receive these positions with the screen. They are excluded from the transcript and session memory. An unavailable companion or an invalid sample leaves the normal voice path in place. When a hint is present the gateway skips speculative actions planned without it.

Use one face and steady lighting. Glasses, movement and looking at another monitor can cause errors. The estimate is unsuitable for precise clicks. Run `Gaze.app/Contents/MacOS/Gaze --preview` from a scratch directory to check the panel and overlay without a camera. Run `python -m pytest tests/test_gaze.py` from the SGLive directory to test the gateway.
