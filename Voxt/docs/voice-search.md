# Voice Search for macOS

Open **Voice Search** under **Features**, from the Voxt menu bar, or through the command palette. The panel is available in macOS builds that include the search companion. Opening it from the sidebar lets you type without starting the microphone.

![Example conversation with sample text and sources](screenshots/voice-search-light.png)

## First search

1. Choose the globe in the panel. Pick a search service, enter its API key and save. Use Command–comma to change the default service or shortcut. A subscription to a chat app does not supply an API key. Providers may charge for requests.
2. Press Control–Option–S once to record. Wait for **Listening**, especially with Bluetooth headsets. Press the shortcut again or click the send arrow to stop and search. Voxt waits for the final transcript. You can also type a question and press Return.
3. Follow the numbered links or open a source below the answer. Check the original pages for important facts. A link indicates where to look, not that a claim is verified.
4. Keep the panel open for follow-ups. Escape cancels a request. Command–W closes the panel and cancels the current search. Drag between **New chat** and the close button to move the window.

Command–N or reopening a closed panel starts a new conversation. New conversations reuse the last service and model you saved or submitted a question to. Opening history alone leaves the default unchanged. An existing conversation keeps its own choice until you explicitly change it.

## Services and data

OpenAI, DeepSeek, Gemini, Grok and Perplexity receive the question and up to six earlier turns for context. Availability depends on the account and model. There is no automatic fallback to another provider.

Tavily and custom search use a separate answer model from the models ready in Voxt. The answer model receives the question, conversation context and retrieved snippets. For follow-ups it first rewrites the question into a standalone query. The search service receives the query, which can include details from previous turns.

Voice input follows Voxt's speech recognition settings. A remote speech provider receives audio. Search does not insert text into the active application. Search API keys are stored in macOS Keychain. Leaving the key field blank keeps the saved key.

Settings and conversations are local JSON files in the Voxt data directory under `VoiceSearch`. The history file contains text and sources, no recordings. Retention limits apply per conversation. Turning off **Keep a history** hides earlier searches and stops saving. A conversation used with history off stays private when saving resumes. Start a new chat to save again. Open the clock button and choose **Clear search history** to delete saved searches, even while history is off. This leaves the model selection and keys intact. Ordinary dictation history export and deletion are separate.

## Custom search

Use HTTPS, or loopback HTTP for local development. The URL cannot contain credentials, a query string or a fragment. Voxt sends a JSON POST and, when configured, an Authorization bearer token. Redirects are refused.

Request

```json
{"query":"MacBook Air weight","max_results":6}
```

Response

```json
{"results":[{"title":"Specifications","url":"https://example.org/specs","content":"Page excerpt"}]}
```

The excerpt can also use `snippet`. Only HTTP and HTTPS source links are accepted.

## Development

Follow the [build guide](development.md) for Go, the Swift helper and Omni runtimes. The full helper build stages the search companion. For panel-only changes, run these commands in the Voxt directory on an Apple silicon Mac.

```sh
scripts/test-search.sh
scripts/build-search.sh
go tool mygo build -skip-dmg
go test ./internal/websearch ./internal/session ./app -run 'Test(Search|VoiceSearch|CitedSearch|PairedSearch|SidebarItems|NestedCitations)'
```

The Swift tests use temporary storage, a simulated recording and an offscreen panel. The Go search tests use in-memory transports and a loopback server. No API credentials are needed. For a manual check, quit any running copy first. Development and installed builds share a single-instance lock and data directory. Ad hoc signing can cause macOS to request permissions again.
