# Try SGLive in Voxt on a Mac

Speak to Voxt, and SGLive looks at your screen, clicks and types. This is an experiment for testing. Use a test account or a test mailbox first, and close what you do not want to share.

## What you need

- A Mac with Apple silicon and macOS 15 or newer.
- The newest Voxt beta for Mac from the [releases](https://github.com/sgl-project/sglang-omni/releases). It must be `voxt-v2.2.1-beta.20261224.294` or newer, better `voxt-v2.2.1-beta.20261224.298` or newer. The betas of 22 December and before cannot use SGLive. Your Voxt keeps its settings.
- [uv](https://docs.astral.sh/uv/), or Python 3.11 or newer.
- The address, the name and the key of a model that can see pictures. A small model on the Mac itself is not good enough for screen tasks.

| Service | `--base-url` | `--model` | Also pass |
|---|---|---|---|
| Claude | not needed | the name of a Claude model, `claude-…` | `--router-model` with a Haiku model, which is faster |
| DeepSeek, or a server that thinks before it answers | its address up to `/v1` | the name the service gives it | `--router-reasoning none --vision-reasoning low` |
| Your own SGLang or vLLM server, or a service that ignores fields it does not know | its address up to `/v1` | the name the service gives it | nothing |

SGLive sends the fields `chat_template_kwargs`, `priority`, `temperature` and `max_tokens`. A strict service, probably also OpenAI with its newer models, answers with HTTP 400, and the script then says so. The request that the script sends to check a model worked with two Qwen models on our own SGLang server. It also worked with the hosted Kimi 3 and Kimi 3.1. It has not been tried with Claude or DeepSeek. Your own server may accept any model name, so the script does not notice a wrong one there.

## Start

1. Quit Voxt from its menu bar icon.
2. In Terminal, get this repository once, or update it with `git pull`:

   ```bash
   git clone https://github.com/sgl-project/sglang-omni.git
   ```

3. In its folder:

   ```bash
   python3 examples/sglive/scripts/voxt_mac.py --model MODEL --base-url ADDRESS
   ```

   The script asks for the key and does not show it. You can also set `SGLIVE_API_KEY`, `SGLIVE_MODEL` and `SGLIVE_BASE_URL`. The key is never written to a file, a log or a command line.
4. The first time, the script stops and names the permissions that are missing. Give them **to the app you ran it in**, such as Terminal, and not to Voxt: in System Settings → Privacy & Security, under Accessibility, Screen & System Audio Recording, and Input Monitoring. Then quit that app completely, open it again and repeat step 3. Every program you run in that app has these permissions too, so turn them off when you no longer need them.
5. Voxt opens. In Settings → Experimental, turn on Tasks and read the notice. Tasks have no shortcut at first: choose one in Settings → Tasks. Without a shortcut, you can type a task on the Tasks page.
6. Bring the app you want to work in to the front, press the task shortcut, say what to do and choose **Send**. Or type it on the Tasks page.

**While Voxt is open this way, every task goes to SGLive**, and you cannot start a task of DeepSeek Harness, such as one that writes code. Open Voxt as usual to have those back. Dictation works as always.

The script installs its packages in `examples/sglive/.venv-voxt`, sends each model one small request to see that it answers, and starts SGLive on this Mac only (`127.0.0.1`). It never updates or closes your Voxt.

## Stop

- **One task:** press Esc, use **Stop** on the card, or click, type or scroll in another app yourself. Moving the mouse alone does not stop it, and neither do your clicks on the card when it asks you something.
- **SGLive:** press Control-C in the terminal. The script stops only the SGLive that it started. To use Voxt as before, quit it and open it as usual.

## What leaves your Mac

During a task, pictures of the display with the app in front, your words, and the names of buttons and windows go to the model service you chose. With more than one display, so do the names of the apps on the others. Voxt turns your speech into text on the Mac, unless you chose an online speech service in its settings.

## A first task

Open the pretend mailbox in a browser. It is a local file, has invented messages, and sends nothing:

```bash
open examples/sglive/bench/common_tasks/apps/comms/mail.html
```

Then say: "Open the message from Harbor Print about the invoice and tell me when it is due." After that, try "Delete this message": a card has to ask you before anything is deleted.

## Known problems

- **The model can take text on the screen for your wish.** In our tests, a message said that invoices go to another address, and one model sent the invoice there in 5 of 10 runs. Use a test mailbox first. SGLive asks before it presses a button named Send or Delete: read who gets the message before you choose **Allow**, and choose **Don't allow** for a question that you do not expect.
- **If a page hangs after a click, the next click can press a button that has just appeared, also Delete, without a question.** In a test on a real Mac with a made-up page, this happened in 21 of 159 tries, always on a page that replaced its own content ([issue](https://github.com/sgl-project/sglang-omni/issues/6035)). Stay at the Mac while SGLive works, and do not use it where a deletion cannot be undone.
- **The question before a deletion does not say what is deleted**, only the name of the button. Look at the message that is open or selected before you allow it.
- **A summary is not fully reliable.** It can leave out a message, also one that SGLive opened, say something that is not in the message, or give a wrong date. Read the original before you rely on it. In two tests on a real Mac, Kimi 3 summed up five new messages of a made-up mailbox 5 times each. In both, 4 of 5 summaries had the main fact of each message.
- **SGLive remembers what you asked earlier in the same task card.** If you ask the same thing again there, it can answer from memory without looking, and miss a new message. A new task on the Tasks page starts a new conversation. This needs a Voxt that contains [#6033](https://github.com/sgl-project/sglang-omni/pull/6033): in an older one, all cards share one memory.
- In a chat, Enter sends the message, and SGLive asks first only if the model says that it should. Read what it types.
- SGLive asks before it presses a button whose name says send, submit, delete or pay. It does not ask before Move to Trash, Archive, Mark as spam or Unsubscribe, or before a button that shows only a picture and has no name. It also does not ask before a key that does something in a mail app: with the shortcuts of Gmail on, `#` deletes a message and `e` archives it, and Command+Shift+D sends a message in Mail.
- SGLive works in one app at a time, the one in front. While it works, leave the mouse and the keyboard alone: a click of yours in another app stops the task.
- If macOS shows a permission, password or keychain dialog, the task ends. Only you can answer it.
- If port 8900 is taken, for example by another SGLive, the script uses another port and says so. Use only one of them at a time, because both would work on the same screen.
- If you close the terminal, SGLive stops. If the script is killed by force, SGLive can stay. `pgrep -fl "gateway --host 127.0.0.1"` lists it, and `kill` with its number stops it. Another SGLive of yours is in that list too.
