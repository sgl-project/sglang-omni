import Foundation
import VoxtBridge

/// Optional pluggable in-keyboard voice capture & transcription backend
/// (e.g. an isolated experimental WebKit bridge).
///
/// `KeyboardModel` depends ONLY on this minimal protocol and defaults to `nil`
/// (100% Route A via the container app). If the backend is unavailable, fails
/// to start, or fails mid-capture, `KeyboardModel` automatically falls back
/// to the standard container-app dictation session so dictation never gets stuck.
@MainActor
public protocol InKeyboardVoiceBackend: AnyObject {
    /// True only when the developer option is enabled and the current ASR
    /// configuration supports standalone in-keyboard capture.
    var isAvailable: Bool { get }

    /// Starts capturing audio directly in the keyboard extension.
    /// Returns `false` if unavailable so the caller immediately falls back to Route A.
    /// If capture fails asynchronously after returning `true` (e.g. permission denied
    /// or iOS blocking capture), invokes `onFailure` so the caller falls back cleanly.
    func start(
        onLevel: @escaping @MainActor (Float) -> Void,
        onFailure: @escaping @MainActor (String) -> Void
    ) -> Bool

    /// Stops capture immediately (releasing the microphone hardware), processes
    /// the recorded audio for `feature`, and delivers the final text or an error.
    func finish(
        feature: DictationFeature,
        onComplete: @escaping @MainActor (Result<String, Error>) -> Void
    )

    /// Transcribes previously captured 16 kHz mono PCM16 audio persisted before
    /// the keyboard dismissed WITHOUT opening the microphone or starting new capture.
    /// Returns `false` if this backend cannot transcribe raw PCM offline so the caller
    /// can rescue the audio into History immediately.
    func transcribeInterruptedPCM(
        _ pcm16: Data,
        feature: DictationFeature,
        liveTranscript: String,
        onComplete: @escaping @MainActor (Result<String, Error>) -> Void
    ) -> Bool

    /// Immediately stops capture and discards any in-flight work.
    func cancel()

    /// Tears down any lazily allocated resources (e.g. when the toggle is turned off).
    func teardown()

    /// Optional callback invoked when asynchronous credential/config checks change `isAvailable`.
    func setAvailabilityChangeHandler(_ handler: (@MainActor () -> Void)?)

    /// Warms up lazily allocated capture resources after the keyboard has appeared
    /// with a valid window and layout frame (never called during `viewDidLoad`).
    func prewarmIfNeeded()

    /// Optional live transcript updates while capturing in-keyboard.
    func setPartialHandler(_ handler: (@MainActor (String) -> Void)?)

    /// Optional callback invoked when ASR finishes before LLM cleanup starts, enabling "Use raw text".
    func setRawSpeechHandler(_ handler: (@MainActor (String) -> Void)?)

    /// Optional callback invoked when LLM polish fails/degrades and raw ASR text is returned instead.
    func setPolishDegradedHandler(_ handler: (@MainActor (String) -> Void)?)

    /// Cancels in-flight LLM cleanup and immediately delivers the raw ASR transcript (returns true if handled).
    @discardableResult
    func useRawNow() -> Bool

    /// Re-runs LLM polish on raw ASR text after polish failure without overwriting already-typed text.
    func repolishRawText(
        _ rawText: String,
        onComplete: @escaping @MainActor (Result<String, Error>) -> Void
    ) -> Bool

    /// Optional callback reporting the active microphone label once capture starts.
    func setInputDeviceHandler(_ handler: (@MainActor (String?) -> Void)?)

    /// Optional callback invoked when the capture hardware has actually opened and started.
    func setStartedHandler(_ handler: (@MainActor () -> Void)?)

    /// Optional callback invoked once when sustained loud stationary noise drowns raw
    /// in-keyboard capture, allowing automatic handoff to the container app's hardware
    /// VoiceProcessingIO session without asking the user to pick a mic mode.
    func setNoisyEnvironmentHandler(_ handler: (@MainActor () -> Void)?)

    /// Notifies the backend that the keyboard left the screen (`viewWillDisappear`) so idle
    /// audio contexts can be closed cleanly instead of lingering into an iOS `interrupted` state.
    func onKeyboardDismiss()

    /// Synchronously returns any 16 kHz mono PCM16 audio buffered so far during an
    /// active capture (used to preserve audio seamlessly across keyboard dismiss/resume).
    func snapshotCapturedPCM() -> Data

    /// Prepends previously captured 16 kHz mono PCM16 audio onto the next recording
    /// so resuming after a brief keyboard dismiss loses zero speech.
    func prependPrefixPCM(_ pcm: Data)

    /// Prepends already-streamed ASR transcript from before a brief keyboard dismiss
    /// so resuming stays on the fast realtime streaming path instead of re-uploading
    /// multi-megabyte WAV audio.
    func prependPrefixTranscript(_ text: String)

    /// Returns currently available microphone inputs for live route selection.
    func availableAudioInputs() -> [AudioInputOption]

    /// Observes live route plug/unplug changes and delivers the updated input list.
    func setAvailableInputsHandler(_ handler: (@MainActor ([AudioInputOption]) -> Void)?)

    /// Hot-switches microphone input (`nil` = Automatic) without interrupting active capture when possible.
    func switchAudioInput(
        to option: AudioInputOption?,
        completion: @escaping @MainActor (Result<String?, Error>) -> Void
    )
}

public extension InKeyboardVoiceBackend {
    func availableAudioInputs() -> [AudioInputOption] { [] }
    func setAvailableInputsHandler(_ handler: (@MainActor ([AudioInputOption]) -> Void)?) {}
    func switchAudioInput(
        to option: AudioInputOption?,
        completion: @escaping @MainActor (Result<String?, Error>) -> Void
    ) {
        completion(.success(option?.name))
    }
    func setAvailabilityChangeHandler(_ handler: (@MainActor () -> Void)?) {}
    func prewarmIfNeeded() {}
    func setPartialHandler(_ handler: (@MainActor (String) -> Void)?) {}
    func setRawSpeechHandler(_ handler: (@MainActor (String) -> Void)?) {}
    func setPolishDegradedHandler(_ handler: (@MainActor (String) -> Void)?) {}
    @discardableResult
    func useRawNow() -> Bool { false }
    func repolishRawText(
        _ rawText: String,
        onComplete: @escaping @MainActor (Result<String, Error>) -> Void
    ) -> Bool {
        false
    }
    func setInputDeviceHandler(_ handler: (@MainActor (String?) -> Void)?) {}
    func setStartedHandler(_ handler: (@MainActor () -> Void)?) {}
    func setNoisyEnvironmentHandler(_ handler: (@MainActor () -> Void)?) {}
    func onKeyboardDismiss() {}
    func snapshotCapturedPCM() -> Data { Data() }
    func prependPrefixPCM(_ pcm: Data) {}
    func prependPrefixTranscript(_ text: String) {}
    func transcribeInterruptedPCM(
        _ pcm16: Data,
        feature: DictationFeature,
        liveTranscript: String,
        onComplete: @escaping @MainActor (Result<String, Error>) -> Void
    ) -> Bool {
        false
    }
}
