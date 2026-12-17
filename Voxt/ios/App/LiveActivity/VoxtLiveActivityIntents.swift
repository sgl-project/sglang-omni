import AppIntents
import Foundation
import VoxtBridge

/// Interactive Dynamic Island / Lock Screen action that stops the active Main App
/// recording and triggers transcription without jumping back to Voxt.
@available(iOS 17.0, *)
struct StopVoxtLiveActivityIntent: LiveActivityIntent {
    static var title: LocalizedStringResource = "Stop and transcribe"
    static var description = IntentDescription("Stops the active Voxt recording and transcribes it.")
    static var openAppWhenRun: Bool = false

    func perform() async throws -> some IntentResult {
        DictationChannel.shared()?.sendLiveActivity(.stop)
        return .result()
    }
}

/// Interactive Dynamic Island action that cancels the active Main App recording.
@available(iOS 17.0, *)
struct CancelVoxtLiveActivityIntent: LiveActivityIntent {
    static var title: LocalizedStringResource = "Cancel recording"
    static var description = IntentDescription("Cancels the active Voxt recording.")
    static var openAppWhenRun: Bool = false

    func perform() async throws -> some IntentResult {
        DictationChannel.shared()?.sendLiveActivity(.cancel)
        return .result()
    }
}
