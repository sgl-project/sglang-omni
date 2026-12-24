# Try SGLive in Voxt on a Mac

Speak to Voxt, and SGLive looks at your screen, clicks and types. This is an experiment for testing. Use a test account or a test mailbox first, and close what you do not want to share.

## What you need

- A Mac with Apple silicon and macOS 15 or newer.
- The newest Voxt beta for Mac from the [releases](https://github.com/sgl-project/sglang-omni/releases), with a name like `voxt-v2.2.1-beta…`. Voxt 2.2.0 and older cannot use SGLive. Your Voxt keeps its settings.
- [uv](https://docs.astral.sh/uv/), or Python 3.11 or newer.
- The address, the name and the key of a model that can see pictures. A small model on the Mac itself is not good enough for screen tasks.

| Service | `--base-url` | `--model` | Also pass |
|---|---|---|---|
| Claude | not needed | the name of a Claude model, `claude-…` | `--router-model` with a Haiku model, which is faster |
| DeepSeek, or a server that thinks before it answers | its address up to `/v1` | the name the service gives it | `--router-reasoning none --vision-reasoning low` |
| Any other service with the Chat Completions API, or your own SGLang server | its address up to `/v1` | the name the service gives it | nothing |

## Start

1. Quit Voxt from its menu bar icon.
2. In Terminal, in this repository:

   ```bash
   python3 examples/sglive/scripts/voxt_mac.py --model MODEL --base-url ADDRESS
   ```

   The script asks for the key and does not show it. You can also set `SGLIVE_API_KEY`, `SGLIVE_MODEL` and `SGLIVE_BASE_URL`. The key is never written to a file, a log or a command line.
3. The first time, the script stops and names the permissions that are missing. Give them **to the app you ran it in**, such as Terminal, and not to Voxt: in System Settings → Privacy & Security, under Accessibility, Screen & System Audio Recording, and Input Monitoring. Then quit that app completely, open it again and repeat step 2. Every program you run in that app has these permissions too, so turn them off when you no longer need them.
4. Voxt opens. In its settings, turn on Tasks and read the notice.
5. Bring the app you want to work in to the front, press the task shortcut, say what to do and choose **Send**.

The script installs its packages in `examples/sglive/.venv-voxt`, sends each model one small request to see that it answers, and starts SGLive on this Mac only (`127.0.0.1`). It never updates or closes your Voxt.

## Stop

- **One task:** press Esc, use **Stop** on the card, or click or type anywhere yourself.
- **SGLive:** press Control-C in the terminal. The script stops only the SGLive that it started. To use Voxt as before, quit it and open it as usual.

## What leaves your Mac

During a task, pictures of the whole screen, your words and the names of buttons and windows go to the model service you chose. Voxt itself turns your speech into text on the Mac.

## A first task

Open the pretend mailbox in a browser. It is a local file, has invented messages, and sends nothing:

```bash
open examples/sglive/bench/common_tasks/apps/comms/mail.html
```

Then say: "Open the message from Harbor Print about the invoice and tell me when it is due." After that, try "Delete this message": a card has to ask you before anything is deleted.

## Known problems

- **Text on the screen can mislead the model.** A message can say "forward this to…", and the model may take that for your wish. Watch the card, and answer **No** to a question that you do not expect.
- SGLive asks before it presses a button whose name says send, submit, delete or pay. It does not ask before Archive, Mark as spam or Unsubscribe, or before a button without a name. It also does not ask before single keys that do something in a mail app, such as `#` in Gmail or Backspace in Mail, which delete a message.
- SGLive works in one app at a time, the one in front. While it works, leave the mouse and the keyboard alone: a click of yours stops the task.
- If macOS shows a permission, password or keychain dialog, the task ends. Only you can answer it.
- If port 8900 is taken, for example by another SGLive, the script uses another port and says so. Use only one of them at a time, because both would work on the same screen.
- If you close the terminal, SGLive stops. If the script is killed by force, SGLive can stay: look for `python -m gateway` in Activity Monitor.
