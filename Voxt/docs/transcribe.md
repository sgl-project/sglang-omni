# Transcribing a file from the command line

`Voxt transcribe` turns a recording on your Mac (a meeting, a voice memo, a screen recording or another video) into SRT subtitles or plain text with the speech model you chose for Transcribe in Settings → Speech models. Use it to archive recordings, or to give a transcript to a language model or a script that summarizes it.

## The command

The executable is the app itself. Voxt must be running:

```sh
VOXT=/Applications/Voxt.app/Contents/MacOS/Voxt
$VOXT transcribe meeting.m4a -o meeting.srt
$VOXT transcribe talk.mp4 --format txt > talk.txt
$VOXT transcribe interview.mov --lang en -o interview.srt
$VOXT transcribe panel.m4a --speakers -o panel.srt
```

- `FILE` is an audio file or a video that macOS reads without extra software: m4a, mp3, wav, aiff, caf, mp4, mov and similar. For a video, Voxt uses its sound. Other containers, such as mkv and webm, fail with exit 5: convert them first, for example with `ffmpeg -i in.mkv -vn out.m4a`.
- `--format` is `srt` (default: numbered cues with start and end times) or `txt` (one line per cue, no times).
- `-o OUT` writes to a file; without it, or with `-o -`, the result goes to stdout. Progress goes to stderr. The file is written only when the transcription finishes, so a failed run leaves no partial file.
- `--lang CODE` is a language hint for the speech model, such as `zh` or `en`. Without it, Voxt uses the same hint as dictation (your main language in Settings → General).
- `--speakers` starts each cue with its speaker (`Speaker 1: …`): see Speaker labels below. It needs MOSS-Transcribe-Diarize as Transcribe's speech model.

Voxt splits the recording at pauses into cues of at most about seven seconds, the same way it transcribes meetings, and leaves out cues where the model heard nothing. A recording without speech gives an empty result and the message "No speech was found."

## Speaker labels

With `--speakers`, Voxt gives the recording to MOSS-Transcribe-Diarize in parts of at most two minutes, the same way it labels the speakers of a meeting after it ends. Each part is told the last labeled lines of the part before it, so a voice keeps its number through the recording. The cues are the model's own segments, not the seven-second ones:

```
1
00:00:00,480 --> 00:00:04,120
Speaker 1: Shall we start with the budget?

2
00:00:04,300 --> 00:00:06,900
Speaker 2: Yes. I sent the numbers this morning.
```

With `--format txt`, each line starts the same way (`Speaker 1: …`). A cue for which the model named no speaker has no label.

- Choose MOSS-Transcribe-Diarize for Transcribe in Settings → Speech models first. With another model the command stops with exit 4 before it recognizes anything, and names the model it needs. MOSS-Transcribe-Diarize knows Chinese and English.
- The cues arrive together when the last part is done. Until then, progress counts the parts that are done.
- The numbers follow the voices of this recording only. Voxt does not name speakers or match them with a meeting's, and one voice can get a second number in a long recording.
- Voxt holds the whole recording in memory while it works: about 115 MB for an hour.
- A running Voxt from before this option refuses the request, and the command says to update Voxt. It never writes a transcript without the labels you asked for.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | Done. |
| 2 | Wrong arguments. |
| 3 | Voxt is not running. |
| 4 | The transcription stopped: no speech model is set up for Transcribe, `--speakers` without MOSS-Transcribe-Diarize, the model failed, or the output file cannot be written. stderr says which. |
| 5 | The file does not exist, or macOS cannot read its sound. |

## Privacy

The command reads the file and converts its sound with macOS's `afconvert`. Then it sends the audio to the running Voxt through a socket in `~/Library/Application Support/VoxtNew` that only your account can open (mode 0600, no network port). Voxt reads none of your folders. The audio goes where Transcribe's audio goes: to the on-device speech model, or to the remote speech service you set up for Transcribe. Voxt keeps nothing of it: no history entry and no recording. Its log notes the length of the audio and the number of cues, not the text.
