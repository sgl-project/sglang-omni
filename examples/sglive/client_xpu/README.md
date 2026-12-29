# SGLive Intel XPU client

A page of its own for SGLive with its models on Intel XPU, at `http://127.0.0.1:8900/xpu`. Main's page, `client/index.html` at `http://127.0.0.1:8900`, is separate and works with the same gateway.

The page talks to the gateway only. The models run on the XPU cards behind the gateway, and the browser neither uses nor detects an Intel GPU.

## Start

1. Start the model services on the XPU cards as in [Intel XPU](../README.md#intel-xpu):

   ```bash
   SGLIVE_DEVICE=xpu WORK_DIR=$W bash scripts/serve_models.sh
   ```

2. Start the gateway from `examples/sglive`. `FRONT_VOICE_DIR` and `--front-hooks` are needed only to choose a voice:

   ```bash
   FRONT_VOICE_DIR=$W/models/MiniCPM-o-4_5/assets python -m gateway \
     --front-ws ws://127.0.0.1:28900/v1/realtime --front-hooks gateway.front_voice:VoiceFront
   ```

3. Open `http://127.0.0.1:8900/xpu`. Browsers allow the microphone on `127.0.0.1` without HTTPS, so forward the port when the gateway runs on another machine (`ssh -N -L 8900:127.0.0.1:8900 <host>`).

| Setting | Meaning |
| --- | --- |
| `--front-ws` | The MiniCPM-o front. Without it there are no spoken replies |
| `--front-hooks gateway.front_voice:VoiceFront` | Lets the page choose the front's voice |
| `FRONT_VOICE_DIR` | Folder of WAV recordings to choose from |
| `FRONT_VOICE` | The WAV the front starts with. Unset, it starts in the model's own voice |

## What the page does

- **Any website**: type an address, or words to search for, or pick one of the sites. Back, forward, reload and tabs work as in a browser. The page opens `http` and `https` addresses only.
- **Direct control**: click, scroll and type on the screen yourself. Doing so stops a running task. The picture comes from Chromium's screencast over a WebSocket of its own.
- **Suggestions**: requests that fit the website in front, below the text box. A click puts one into the box to edit or send.
- **Talk**: microphone with a level meter, typed requests, answers to the agent's questions, Stop (also Esc), and confirmation of risky actions.
- **One voice**: every open page used to play the replies, and the microphone of one heard the other. Now only the window that used the voice last plays and listens; another one offers "Use the voice in this window", which turns the microphone of the first one off. While an XPU page has the voice, main's page stays silent until its microphone is turned on.
- **Voice**: a voice from the folder, with its recording to listen to, or a recording of up to 30 s that the browser can decode. MiniCPM-o reads its voice only when a session opens, so a change opens the voice session again and the front forgets what it heard. An uploaded recording stays in the gateway's memory until it stops, and goes only to the front server.
- **Clear session**: stops the task and forgets the conversation, also in the front.
- **Live subtitles**: off by default. While you speak, the speech so far is transcribed about once a second for display, which gives the recognizer one more request each time. The gateway acts on its own transcript only.
- **Backend status**: the device, card count and attention backend that the router's SGLang server reports at `/server_info`. The speech recognition and front servers do not report their device, so the page does not show one for them. A device other than `xpu` is marked red.
- **Timing**: seconds from the detected end of speech, or from sending a typed request, to the transcript, the task, the first action, the first reply audio and the end, measured in the page.

## Not supported

- Choosing the browser that the agent operates. The gateway opens Chromium at the start (`--start-url`, `--browser-profile`).
- Copying text or files out of the operated browser, and its sound.
- Choosing the microphone or speaker, and a Chinese page. Main's page has both.
- Stereo speech from `--tts-base-url`.

## Files

| File | Responsibility |
| --- | --- |
| `index.html`, `css/client.css` | Layout |
| `js/app.js` | Controls and gateway events |
| `js/screen.js` | Screen picture, mouse and keyboard |
| `js/suggestions.js` | Websites and suggested requests |
| `js/config.js` | Backend status, voice, subtitle and clear requests |
| `js/connection.js` | WebSocket and reconnection |
| `js/audio.js`, `js/microphone-worklet.js` | Capture, playback, recording conversion |
| `js/subtitles.js`, `js/timing.js` | Live subtitles, turn timing |
| `../gateway/xpu.py` | Serves the page and answers its requests under `/xpu/` |
| `../gateway/xpu_screen.py` | Streams the browser's picture and passes on mouse, keyboard and addresses |
| `../gateway/front_voice.py` | Opens the front session with the chosen voice |
| `../tests/test_client_xpu.py`, `../tests/test_xpu_screen.py`, `../tests/test_front_voice.py` | Tests |
