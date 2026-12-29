import Combine
import Foundation
import KotoLiveActivityKit
import KotoSessionKit
import VoxtBridge
#if canImport(UIKit)
import UIKit
#endif
#if canImport(ActivityKit) && os(iOS)
import ActivityKit
#endif

/// Abstraction over ActivityKit (`KotoLiveActivityController`) so lifecycle transitions
/// can be verified deterministically in macOS `swift test`.
@MainActor
public protocol VoxtLiveActivityDriving: AnyObject {
    var isLiveActivityActive: Bool { get }
    var areLiveActivitiesEnabled: Bool { get }
    func startOrUpdate(sessionId: String, title: String, state: KotoLiveState)
    func retryIfNeeded()
    func end()
    func cleanupOrphans()
}

public extension VoxtLiveActivityDriving {
    var isLiveActivityActive: Bool { false }
    var areLiveActivitiesEnabled: Bool { false }
    func retryIfNeeded() {}
    func cleanupOrphans() {}
}

/// Real iOS driver backed by KotoCore's zero-Go `KotoLiveActivityController`
/// with 1.5s foreground / 2.0s background leading+trailing coalescing.
@MainActor
public final class KotoLiveActivityDriver: VoxtLiveActivityDriving {
    #if canImport(ActivityKit) && os(iOS)
    private let controller = KotoLiveActivityController(minUpdateInterval: 1.5)
    #endif
    private var pendingRetry: (sessionId: String, title: String, state: KotoLiveState)?

    public init() {}

    public var areLiveActivitiesEnabled: Bool {
        #if canImport(ActivityKit) && os(iOS)
        if #available(iOS 16.2, *) {
            return controller.isSupported
        }
        #endif
        return false
    }

    public var isLiveActivityActive: Bool {
        #if canImport(ActivityKit) && os(iOS)
        if #available(iOS 16.2, *) {
            return controller.isActive
                || Activity<KotoSessionAttributes>.activities.contains(where: { $0.activityState == .active })
        }
        #endif
        return false
    }

    public func cleanupOrphans() {
        pendingRetry = nil
        #if canImport(ActivityKit) && os(iOS)
        guard #available(iOS 16.2, *) else { return }
        controller.endAllExisting(finalState: nil)
        #endif
    }

    public func startOrUpdate(sessionId: String, title: String, state: KotoLiveState) {
        #if canImport(ActivityKit) && os(iOS)
        guard #available(iOS 16.2, *), controller.isSupported else { return }
        let isBackground = UIApplication.shared.applicationState == .background
        let interval: TimeInterval = isBackground ? 2.0 : 1.5
        do {
            let ok = try controller.startOrUpdate(
                sessionId: sessionId,
                title: title,
                state: state,
                staleAfter: 1800,
                intervalOverride: interval
            )
            pendingRetry = ok ? nil : (sessionId, title, state)
        } catch {
            // ActivityKit rejects new activities in background unless launched via LiveActivityIntent;
            // record the failure and retry on foreground return.
            DiagnosticsLog.shared.record(.app, "live_activity.start.error", fields: [
                "bg": isBackground ? "true" : "false",
                "err": String(error.localizedDescription.prefix(160)),
            ])
            pendingRetry = (sessionId, title, state)
        }
        #endif
    }

    public func retryIfNeeded() {
        guard let pending = pendingRetry else { return }
        startOrUpdate(sessionId: pending.sessionId, title: pending.title, state: pending.state)
    }

    public func end() {
        pendingRetry = nil
        #if canImport(ActivityKit) && os(iOS)
        guard #available(iOS 16.2, *) else { return }
        controller.end(finalState: nil)
        if Activity<KotoSessionAttributes>.activities.contains(where: { $0.activityState == .active }) {
            controller.endAllExisting(finalState: nil)
        }
        #endif
    }
}

/// Pure mapper translating Main App `VoiceSession` state into KotoCore's generic `KotoLiveState`.
/// Keeps JSON payload strictly well under Apple's 4 KB ceiling (~400–550 bytes worst case).
public enum VoxtLiveActivityMapper {
    public static func liveState(
        for state: SessionState,
        feature: Feature,
        startedAt: Date?,
        liveTranscript: String,
        inputDevice: String?,
        elapsedSeconds: Int = 0,
        segments: [KotoSpeakerSegment] = [],
        pausedByInterruption: Bool = false,
        engineLabel: String = ""
    ) -> KotoLiveState? {
        // Prefer latest finalized streaming segment over volatile token jitter when available.
        let bestCaptionSource: String = {
            if let lastFinal = segments.last(where: { $0.isFinal && !$0.displayText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }) {
                return lastFinal.displayText
            }
            if let lastAny = segments.last(where: { !$0.displayText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }) {
                return lastAny.displayText
            }
            return liveTranscript
        }()
        let trimmed = bestCaptionSource
            .replacingOccurrences(of: "\n", with: " ")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let tail = trimmed.count > 110 ? "…" + String(trimmed.suffix(109)) : trimmed
        let isStreaming = !trimmed.isEmpty || !segments.isEmpty

        let device = inputDevice?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let cleanEngine = engineLabel.trimmingCharacters(in: .whitespacesAndNewlines)
        let distinctSpeakers = KotoAdaptiveTimeline.distinctSpeakerIDs(in: segments)

        let secondary: String = {
            if distinctSpeakers.count >= 2, let activeSpeaker = segments.last?.speaker {
                let badge = KotoSpeakerNormalizer.shortBadge(activeSpeaker)
                let label = "\(badge) \(distinctSpeakers.count)p"
                return String(label.prefix(32))
            }
            if !isStreaming, !cleanEngine.isEmpty, !device.isEmpty {
                return String("\(cleanEngine) \(device)".prefix(32))
            }
            if !device.isEmpty {
                return String(device.prefix(32))
            }
            return String(cleanEngine.prefix(32))
        }()

        let controlMode = isStreaming ? "live" : "ambient"

        switch state {
        case .starting:
            return KotoLiveState(
                state: "active",
                stage: feature.rawValue,
                controlMode: "ambient",
                elapsedSeconds: 0,
                startedAt: startedAt ?? Date(),
                primaryLine: "",
                secondaryLine: secondary,
                progress: 0
            )
        case .recording:
            return KotoLiveState(
                state: "active",
                stage: feature.rawValue,
                controlMode: controlMode,
                elapsedSeconds: 0, // Timer driven by startedAt at 0 Hz IPC!
                startedAt: startedAt ?? Date(),
                primaryLine: tail,
                secondaryLine: secondary,
                progress: 0
            )
        case .paused:
            return KotoLiveState(
                state: pausedByInterruption ? "interrupted" : "paused",
                stage: feature.rawValue,
                controlMode: controlMode,
                elapsedSeconds: max(0, elapsedSeconds),
                startedAt: nil,
                primaryLine: tail,
                secondaryLine: secondary,
                progress: 0
            )
        case .recognizing:
            return KotoLiveState(
                state: "finishing",
                stage: feature.rawValue,
                controlMode: controlMode,
                elapsedSeconds: max(0, elapsedSeconds),
                startedAt: nil,
                primaryLine: tail,
                secondaryLine: secondary,
                progress: 0.40
            )
        case .composing:
            return KotoLiveState(
                state: "finishing",
                stage: feature.rawValue,
                controlMode: controlMode,
                elapsedSeconds: max(0, elapsedSeconds),
                startedAt: nil,
                primaryLine: tail,
                secondaryLine: secondary,
                progress: 0.80
            )
        case .idle, .done, .failed:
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
    private let onTogglePause: () -> Void
    private var observation: DarwinObservation?
    private var isLive = false

    public init(
        channel: DictationChannel?,
        driver: VoxtLiveActivityDriving? = nil,
        onStop: @escaping () -> Void,
        onCancel: @escaping () -> Void,
        onTogglePause: @escaping () -> Void = {}
    ) {
        self.channel = channel
        self.driver = driver ?? KotoLiveActivityDriver()
        self.onStop = onStop
        self.onCancel = onCancel
        self.onTogglePause = onTogglePause
        self.observation = channel?.observe(.liveActivity) { [weak self] in
            Task { @MainActor in
                self?.processPendingCommand()
            }
        }
    }

    /// Retries any Live Activity start/update that failed while the app was backgrounded.
    public func retryIfNeeded() {
        driver.retryIfNeeded()
    }

    /// Cleans up any orphaned Live Activity left behind from a prior crash/termination.
    public func cleanupOrphansOnLaunch() {
        isLive = false
        driver.cleanupOrphans()
    }

    public var isLiveActivityActive: Bool {
        driver.isLiveActivityActive
    }

    public var areLiveActivitiesEnabled: Bool {
        driver.areLiveActivitiesEnabled
    }

    @discardableResult
    public func sync(
        state: SessionState,
        feature: Feature,
        startedAt: Date?,
        liveTranscript: String,
        inputDevice: String?,
        elapsedSeconds: Int = 0,
        segments: [KotoSpeakerSegment] = [],
        pausedByInterruption: Bool = false,
        engineLabel: String = ""
    ) -> Bool {
        if let mapped = VoxtLiveActivityMapper.liveState(
            for: state,
            feature: feature,
            startedAt: startedAt,
            liveTranscript: liveTranscript,
            inputDevice: inputDevice,
            elapsedSeconds: elapsedSeconds,
            segments: segments,
            pausedByInterruption: pausedByInterruption,
            engineLabel: engineLabel
        ) {
            driver.startOrUpdate(sessionId: Self.defaultSessionID, title: "Voxt", state: mapped)
            let active = driver.isLiveActivityActive
            isLive = active
            return active
        } else if isLive || driver.isLiveActivityActive {
            isLive = false
            driver.end()
        }
        return false
    }

    public func processPendingCommand() {
        guard let cmd = channel?.consumeLiveActivityCommand() else { return }
        switch cmd.action {
        case .stop:
            onStop()
        case .cancel:
            onCancel()
        case .togglePause:
            onTogglePause()
        }
    }

    public func bind(
        to session: VoiceSession,
        engineLabel: @escaping () -> String = { "" },
        cancellables: inout Set<AnyCancellable>
    ) {
        let push: (
            _ state: SessionState?,
            _ transcript: String?,
            _ segments: [KotoSpeakerSegment]?,
            _ device: String?,
            _ pausedByInterruption: Bool?
        ) -> Void = { [weak self, weak session] stateOverride, transcriptOverride, segmentsOverride, deviceOverride, interruptedOverride in
            guard let self, let session else { return }
            self.sync(
                state: stateOverride ?? session.state,
                feature: session.feature,
                startedAt: session.startedAt,
                liveTranscript: transcriptOverride ?? session.liveTranscript,
                inputDevice: deviceOverride ?? session.activeInputDevice,
                elapsedSeconds: Int(session.elapsedRecordedSeconds.rounded()),
                segments: segmentsOverride ?? session.liveSegments,
                pausedByInterruption: interruptedOverride ?? session.pausedByInterruption,
                engineLabel: engineLabel()
            )
        }
        // `@Published` publishers fire in `willSet` (before the stored property updates),
        // so forward each incoming value explicitly and deduplicate redundant writes.
        session.$state
            .removeDuplicates()
            .dropFirst()
            .sink { newState in push(newState, nil, nil, nil, nil) }
            .store(in: &cancellables)
        session.$liveTranscript
            .removeDuplicates()
            .dropFirst()
            .sink { newTranscript in push(nil, newTranscript, nil, nil, nil) }
            .store(in: &cancellables)
        session.$liveSegments
            .removeDuplicates()
            .dropFirst()
            .sink { newSegments in push(nil, nil, newSegments, nil, nil) }
            .store(in: &cancellables)
        session.$activeInputDevice
            .removeDuplicates()
            .dropFirst()
            .sink { newDevice in push(nil, nil, nil, newDevice, nil) }
            .store(in: &cancellables)
        session.$pausedByInterruption
            .removeDuplicates()
            .dropFirst()
            .sink { newInterrupted in push(nil, nil, nil, nil, newInterrupted) }
            .store(in: &cancellables)
    }
}
