import AppIntents
import Foundation
import VoxtBridge
#if VOXT_MAIN_APP
import ActivityKit
import KotoLiveActivityKit
import VoxtKit
import VoxtUI
#endif

#if VOXT_MAIN_APP
@available(iOS 17.0, *)
private func endOrphanedLiveActivitiesIfIdle() async {
    let isBusy = await MainActor.run {
        let status = VoxtSystemIntentBridge.shared.recordingStatus()
        return status != .idle && status != .done && status != .failed
    }
    guard !isBusy else { return }
    for activity in Activity<KotoSessionAttributes>.activities {
        await activity.end(nil, dismissalPolicy: .immediate)
    }
}
#endif

/// Interactive Dynamic Island / Lock Screen action that pauses or resumes the active Main App
/// recording without leaving the Lock Screen or current app.
@available(iOS 17.0, *)
struct PauseResumeVoxtLiveActivityIntent: LiveActivityIntent {
    static var title: LocalizedStringResource = "Pause or resume recording"
    static var description = IntentDescription("Pauses or resumes the active Voxt recording.")
    static var openAppWhenRun: Bool = false
    static var authenticationPolicy: IntentAuthenticationPolicy = .alwaysAllowed
    static var isDiscoverable: Bool = false

    func perform() async throws -> some IntentResult {
        #if VOXT_MAIN_APP
        await VoxtSystemIntentBridge.shared.togglePauseResumeForLiveActivity()
        await endOrphanedLiveActivitiesIfIdle()
        #else
        DictationChannel.shared()?.sendLiveActivity(.togglePause)
        #endif
        return .result()
    }
}

#if VOXT_MAIN_APP
@available(iOS 18.0, *)
extension PauseResumeVoxtLiveActivityIntent: AudioRecordingIntent {}
#endif

/// Interactive Dynamic Island / Lock Screen action that stops the active Main App
/// recording and triggers transcription without jumping back to Voxt.
@available(iOS 17.0, *)
struct StopVoxtLiveActivityIntent: LiveActivityIntent {
    static var title: LocalizedStringResource = "Stop and transcribe"
    static var description = IntentDescription("Stops the active Voxt recording and transcribes it.")
    static var openAppWhenRun: Bool = false
    static var authenticationPolicy: IntentAuthenticationPolicy = .alwaysAllowed
    static var isDiscoverable: Bool = false

    func perform() async throws -> some IntentResult {
        #if VOXT_MAIN_APP
        let handled = await VoxtSystemIntentBridge.shared.stopFromLiveActivity()
        if !handled {
            await endOrphanedLiveActivitiesIfIdle()
        }
        #else
        DictationChannel.shared()?.sendLiveActivity(.stop)
        #endif
        return .result()
    }
}

/// Interactive Dynamic Island action that cancels the active Main App recording.
@available(iOS 17.0, *)
struct CancelVoxtLiveActivityIntent: LiveActivityIntent {
    static var title: LocalizedStringResource = "Cancel recording"
    static var description = IntentDescription("Cancels the active Voxt recording.")
    static var openAppWhenRun: Bool = false
    static var authenticationPolicy: IntentAuthenticationPolicy = .alwaysAllowed
    static var isDiscoverable: Bool = false

    func perform() async throws -> some IntentResult {
        #if VOXT_MAIN_APP
        let handled = await VoxtSystemIntentBridge.shared.cancelFromLiveActivity()
        if !handled {
            await endOrphanedLiveActivitiesIfIdle()
        }
        #else
        DictationChannel.shared()?.sendLiveActivity(.cancel)
        #endif
        return .result()
    }
}

/// Starts a background Voxt audio recording from the Action Button, Control Center,
/// Lock Screen, Siri, or Shortcuts without bringing the main app forward.
/// Guarded with `VOXT_MAIN_APP` so `VoxtLiveActivityExtension` stays zero-Go even when
/// `VoxtUI.swiftmodule` is already present in DerivedData, and marked non-discoverable
/// in the extension so Siri / Shortcuts never register a duplicate intent.
@available(iOS 18.0, *)
struct StartVoxtRecordingIntent: AudioRecordingIntent, LiveActivityIntent {
    static var title: LocalizedStringResource = "Start Voxt Recording"
    static var description = IntentDescription("Starts recording audio in the background with Voxt.")
    static var openAppWhenRun: Bool = false
    @available(iOS 26.0, *)
    static var supportedModes: IntentModes { [.background, .foreground(.dynamic)] }
    static var authenticationPolicy: IntentAuthenticationPolicy = .alwaysAllowed
    #if !VOXT_MAIN_APP
    static var isDiscoverable: Bool = false
    #endif

    @Parameter(title: "Toggle if Recording", default: false)
    var toggleIfRecording: Bool

    init() {
        self.toggleIfRecording = false
    }

    init(toggleIfRecording: Bool) {
        self.toggleIfRecording = toggleIfRecording
    }

    func perform() async throws -> some IntentResult {
        #if VOXT_MAIN_APP
        let inForeground = !VoxtProcessLifecycle.shared.isBackground
        let outcome: VoxtSystemIntentBridge.IntentStartOutcome
        if toggleIfRecording {
            outcome = try await VoxtSystemIntentBridge.shared.toggleRecordingForAudioIntent(
                isInForeground: inForeground
            ).outcome
        } else {
            outcome = try await VoxtSystemIntentBridge.shared.startRecordingForAudioIntent(
                isInForeground: inForeground
            )
        }
        switch outcome {
        case .started, .scheduledAfterForegroundReturn:
            return .result()
        case .needsForeground:
            if #available(iOS 26.0, *) {
                try await continueInForeground(alwaysConfirm: false)
                if toggleIfRecording {
                    _ = try await VoxtSystemIntentBridge.shared.toggleRecordingForAudioIntent(isInForeground: true)
                } else {
                    _ = try await VoxtSystemIntentBridge.shared.startRecordingForAudioIntent(isInForeground: true)
                }
                return .result()
            }
            throw VoxtSystemIntentBridge.BridgeError.recordingFailed(
                NSLocalizedString("Open Voxt and enable Live Activities to record from Siri.", comment: "")
            )
        }
        #else
        // In the widget extension process, ask the host app process to start instead of faking success.
        return .result()
        #endif
    }
}
