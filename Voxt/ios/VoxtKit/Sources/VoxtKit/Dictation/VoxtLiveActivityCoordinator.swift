import Combine
import Foundation
import KotoLiveActivityKit
import VoxtBridge

/// Abstraction over ActivityKit (`KotoLiveActivityController`) so lifecycle transitions
/// can be verified deterministically in macOS `swift test`.
@MainActor
public protocol VoxtLiveActivityDriving: AnyObject {
    func startOrUpdate(sessionId: String, title: String, state: KotoLiveState)
    func end()
}

/// Real iOS driver backed by KotoCore's zero-Go `KotoLiveActivityController`.
@MainActor
public final class KotoLiveActivityDriver: VoxtLiveActivityDriving {
    #if canImport(ActivityKit) && os(iOS)
    private let controller = KotoLiveActivityController(minUpdateInterval: 0.75)
    #endif

    public init() {}

    public func startOrUpdate(sessionId: String, title: String, state: KotoLiveState) {
        #if canImport(ActivityKit) && os(iOS)
        guard #available(iOS 16.2, *), controller.isSupported else { return }
        _ = try? controller.startOrUpdate(sessionId: sessionId, title: title, state: state, staleAfter: 1800)
        #endif
    }

    public func end() {
        #if canImport(ActivityKit) && os(iOS)
        guard #available(iOS 16.2, *) else { return }
        controller.end(finalState: nil)
        #endif
    }
}

/// Pure mapper translating Main App `VoiceSession` state into KotoCore's generic `KotoLiveState`.
public enum VoxtLiveActivityMapper {
    public static func liveState(
        for state: SessionState,
        feature: Feature,
        startedAt: Date?,
        liveTranscript: String,
        inputDevice: String?,
        elapsedSeconds: Int = 0
    ) -> KotoLiveState? {
        let trimmed = liveTranscript
            .replacingOccurrences(of: "\n", with: " ")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let tail = trimmed.count > 120 ? "…" + String(trimmed.suffix(119)) : trimmed
        let device = inputDevice?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        switch state {
        case .recording:
            return KotoLiveState(
                state: "active",
                stage: feature.rawValue,
                controlMode: "passive",
                elapsedSeconds: elapsedSeconds,
                startedAt: startedAt ?? Date(),
                primaryLine: tail,
                secondaryLine: device,
                progress: 0
            )
        case .paused:
            return KotoLiveState(
                state: "paused",
                stage: feature.rawValue,
                controlMode: "passive",
                elapsedSeconds: elapsedSeconds,
                startedAt: nil,
                primaryLine: tail,
                secondaryLine: device,
                progress: 0
            )
        case .recognizing, .composing:
            return KotoLiveState(
                state: "finishing",
                stage: feature.rawValue,
                controlMode: "passive",
                elapsedSeconds: 0,
                startedAt: nil,
                primaryLine: tail,
                secondaryLine: device,
                progress: 0
            )
        case .idle, .starting, .done, .failed:
            return nil
        }
    }
}

/// Coordinates Dynamic Island & Lock Screen Live Activity exclusively for Main App
/// `VoiceSession` recordings (NEVER keyboard sessions, so foreground keyboard usage
/// stays completely free of Live Activity visual clutter).
@MainActor
public final class VoxtLiveActivityCoordinator {
    public static let defaultSessionID = "voxt-main-voice"

    private let channel: DictationChannel?
    private let driver: VoxtLiveActivityDriving
    private let onStop: () -> Void
    private let onCancel: () -> Void
    private var observation: DarwinObservation?
    private var isLive = false

    public init(
        channel: DictationChannel?,
        driver: VoxtLiveActivityDriving? = nil,
        onStop: @escaping () -> Void,
        onCancel: @escaping () -> Void
    ) {
        self.channel = channel
        self.driver = driver ?? KotoLiveActivityDriver()
        self.onStop = onStop
        self.onCancel = onCancel
        self.observation = channel?.observe(.liveActivity) { [weak self] in
            Task { @MainActor in
                self?.processPendingCommand()
            }
        }
    }

    public func sync(
        state: SessionState,
        feature: Feature,
        startedAt: Date?,
        liveTranscript: String,
        inputDevice: String?,
        elapsedSeconds: Int = 0
    ) {
        if let mapped = VoxtLiveActivityMapper.liveState(
            for: state,
            feature: feature,
            startedAt: startedAt,
            liveTranscript: liveTranscript,
            inputDevice: inputDevice,
            elapsedSeconds: elapsedSeconds
        ) {
            isLive = true
            driver.startOrUpdate(sessionId: Self.defaultSessionID, title: "Voxt", state: mapped)
        } else if isLive {
            isLive = false
            driver.end()
        }
    }

    public func processPendingCommand() {
        guard let cmd = channel?.consumeLiveActivityCommand() else { return }
        switch cmd.action {
        case .stop:
            onStop()
        case .cancel:
            onCancel()
        }
    }

    public func bind(to session: VoiceSession, cancellables: inout Set<AnyCancellable>) {
        let push: () -> Void = { [weak self, weak session] in
            guard let self, let session else { return }
            self.sync(
                state: session.state,
                feature: session.feature,
                startedAt: session.startedAt,
                liveTranscript: session.liveTranscript,
                inputDevice: session.activeInputDevice,
                elapsedSeconds: Int(session.elapsedRecordedSeconds.rounded())
            )
        }
        session.$state.dropFirst().sink { _ in push() }.store(in: &cancellables)
        session.$liveTranscript.dropFirst().sink { _ in push() }.store(in: &cancellables)
        session.$activeInputDevice.dropFirst().sink { _ in push() }.store(in: &cancellables)
        session.$elapsedRecordedSeconds.dropFirst().sink { _ in push() }.store(in: &cancellables)
    }
}
