import Foundation
import KotoSessionKit
import VoxtKit

/// Main-actor bridge connecting iOS system entry points (`AppIntents`, `AudioRecordingIntent`,
/// `IndexedEntity`, `EntityPropertyQuery`, Control Center widgets, Siri, and Shortcuts) to the
/// single live `AppModel`.
///
/// Organized into 6 orthogonal composable layers so external AIs and Shortcuts automations
/// can assemble arbitrary workflows without app updates:
/// 1. Capture Transport (`start`, `toggle`, `pauseOrResume`, `stop`, `cancel`, `status`)
/// 2. Query & N:M Graph (`find*`, `all*`, `recordingsForSummary`, `summariesForRecording`)
/// 3. N:M Synthesis (`summarizeRecordings`, `combineSummaries`, `summarizeTodayRecordings`)
/// 4. Arbitrary-Context Q&A (`askContext`, `askRecentMemory`, `askSummary`)
/// 5. Text Process (`processText`)
/// 6. Dynamic MCP Dispatch (`connectedConnectors`, `sendSummaryToConnector`, `sendRecordingToConnector`)
@MainActor
public final class VoxtSystemIntentBridge {
    public static let shared = VoxtSystemIntentBridge()

    public enum RecordingStatusSnapshot: String, Equatable, Sendable {
        case idle
        case starting
        case recording
        case paused
        case recognizing
        case composing
        case done
        case failed
    }

    public enum IntentStartOutcome: Equatable, Sendable {
        case started
        case needsForeground(liveActivitiesEnabled: Bool)
        case scheduledAfterForegroundReturn
    }

    public enum TextProcessMode: String, Equatable, Sendable {
        case clean
        case translate
        case rewrite
        case custom
    }

    public struct SummarySnapshot: Identifiable, Equatable, Sendable {
        public let id: UUID
        public let title: String
        public let body: String
        public let takeaways: [String]
        public let todos: [String]
        public let createdAt: Date
        public let updatedAt: Date
        public let seconds: Double
        public let sourceRecordingIDs: [UUID]

        public init(
            id: UUID,
            title: String,
            body: String,
            takeaways: [String],
            todos: [String],
            createdAt: Date,
            updatedAt: Date? = nil,
            seconds: Double,
            sourceRecordingIDs: [UUID] = []
        ) {
            self.id = id
            self.title = title
            self.body = body
            self.takeaways = takeaways
            self.todos = todos
            self.createdAt = createdAt
            self.updatedAt = updatedAt ?? createdAt
            self.seconds = seconds
            self.sourceRecordingIDs = sourceRecordingIDs
        }

        public var sourceCount: Int { sourceRecordingIDs.count }

        public var formattedMarkdown: String {
            var sections: [String] = []
            let cleanTitle = title.trimmingCharacters(in: .whitespacesAndNewlines)
            if !cleanTitle.isEmpty {
                sections.append("# \(cleanTitle)")
            }
            let cleanBody = body.trimmingCharacters(in: .whitespacesAndNewlines)
            if !cleanBody.isEmpty {
                sections.append(cleanBody)
            }
            let cleanTakeaways = takeaways
                .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
                .filter { !$0.isEmpty }
            if !cleanTakeaways.isEmpty {
                let bullets = cleanTakeaways.map { "- \($0)" }.joined(separator: "\n")
                sections.append("## Takeaways\n\(bullets)")
            }
            let cleanTodos = todos
                .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
                .filter { !$0.isEmpty }
            if !cleanTodos.isEmpty {
                let checks = cleanTodos.map { "- [ ] \($0)" }.joined(separator: "\n")
                sections.append("## Action Items\n\(checks)")
            }
            return sections.joined(separator: "\n\n")
        }
    }

    public struct RecordingSnapshot: Identifiable, Equatable, Sendable {
        public let id: UUID
        public let title: String
        public let text: String
        public let rawSpeech: String
        public let date: Date
        public let seconds: Double
        public let feature: String
        public let summaryCount: Int

        public init(
            id: UUID,
            title: String,
            text: String,
            rawSpeech: String = "",
            date: Date,
            seconds: Double,
            feature: String = Feature.transcribe.rawValue,
            summaryCount: Int = 0
        ) {
            self.id = id
            self.title = title
            self.text = text
            self.rawSpeech = rawSpeech.isEmpty ? text : rawSpeech
            self.date = date
            self.seconds = seconds
            self.feature = feature
            self.summaryCount = summaryCount
        }
    }

    public struct ConnectorSnapshot: Identifiable, Equatable, Sendable {
        public let id: String
        public let name: String
        public let kind: String
        public let endpoint: String
        public let defaultTool: String
        public let autoSaveEnabled: Bool

        public init(
            id: String,
            name: String,
            kind: String,
            endpoint: String,
            defaultTool: String,
            autoSaveEnabled: Bool
        ) {
            self.id = id
            self.name = name
            self.kind = kind
            self.endpoint = endpoint
            self.defaultTool = defaultTool
            self.autoSaveEnabled = autoSaveEnabled
        }
    }

    public enum BridgeError: LocalizedError, Equatable {
        case noRecordings
        case noRecordingsToday
        case noSummaries
        case noRecentMemory
        case recordingNotFound(UUID)
        case summaryNotFound(UUID)
        case connectorNotFound(String)
        case emptyQuestion
        case emptyText
        case timeoutWaitingForTranscript
        case recordingFailed(String)

        public var errorDescription: String? {
            switch self {
            case .noRecordings:
                return L("No Voxt recordings are available yet.")
            case .noRecordingsToday:
                return L("You do not have any Voxt recordings from today yet.")
            case .noSummaries:
                return L("No Voxt summaries are available yet.")
            case .noRecentMemory:
                return L("No Voxt recordings or summaries were found in this time range.")
            case .recordingNotFound(let id):
                return L("Could not find the Voxt recording with ID %@.", id.uuidString)
            case .summaryNotFound(let id):
                return L("Could not find the Voxt summary with ID %@.", id.uuidString)
            case .connectorNotFound(let id):
                return L("Could not find a connected app with ID %@.", id)
            case .emptyQuestion:
                return L("Please provide a question to ask about the summary.")
            case .emptyText:
                return L("Please provide text to process.")
            case .timeoutWaitingForTranscript:
                return L("Timed out waiting for the recording transcript to finish.")
            case .recordingFailed(let reason):
                return reason
            }
        }
    }

    private static let maxContextCharacters = 24_000

    private weak var registeredModel: AppModel?
    private var retainedLiveModel: AppModel?
    public var onSpotlightIndexUpdated: (() -> Void)?

    private init() {}

    /// Returns the shared live `AppModel` instance so SwiftUI and background intents operate on
    /// the exact same session and SQLite store.
    public func resolveOrCreateLiveModel() -> AppModel {
        if let existing = registeredModel ?? retainedLiveModel {
            registeredModel = existing
            return existing
        }
        let created = AppModel.live()
        retainedLiveModel = created
        registeredModel = created
        return created
    }

    /// Registers a specific `AppModel` instance (primarily used by tests).
    public func register(_ model: AppModel) {
        registeredModel = model
    }

    /// Clears test registrations without touching disk data.
    public func resetForTesting() {
        registeredModel = nil
        retainedLiveModel = nil
    }

    private func activeModel(markUsed: Bool = false) -> AppModel {
        let model = registeredModel ?? resolveOrCreateLiveModel()
        if markUsed {
            model.markFeatureUsed(.systemVoiceAccess)
        }
        return model
    }

    // MARK: - Layer 1: Capture Transport

    public func recordingStatus() -> RecordingStatusSnapshot {
        let model = activeModel()
        switch model.session.state {
        case .idle: return .idle
        case .starting: return .starting
        case .recording: return .recording
        case .paused: return .paused
        case .recognizing: return .recognizing
        case .composing: return .composing
        case .done: return .done
        case .failed: return .failed
        }
    }

    /// Routes the live app UI directly to a specific summary artifact (used by `OpenIntent` & Siri taps).
    public func openSummary(id: UUID) {
        activeModel(markUsed: true).openSummary(id: id)
    }

    /// Routes the live app UI directly to a specific recording entry (used by `OpenIntent` & Siri taps).
    public func openRecording(id: UUID) {
        activeModel(markUsed: true).openRecording(id: id)
    }

    /// Hard-guarded start flow for `AudioRecordingIntent`:
    /// iOS 18–27 terminates an `AudioRecordingIntent` with SIGTRAP if `perform()` returns
    /// with an active audio session and no active Live Activity.
    public func startRecordingForAudioIntent(feature: Feature? = nil, isInForeground: Bool) async throws -> IntentStartOutcome {
        let model = activeModel(markUsed: true)
        let targetFeature = feature ?? .transcribe
        if model.session.state == .recognizing || model.session.state == .composing {
            _ = model.ensureLiveActivityStartedForActiveSession()
            return .started
        }
        if model.session.state == .recording {
            if model.ensureLiveActivityStartedForActiveSession() {
                return .started
            }
            if !isInForeground {
                return .needsForeground(liveActivitiesEnabled: model.areLiveActivitiesEnabled)
            }
            return .scheduledAfterForegroundReturn
        }
        if model.session.state == .paused {
            let liveActive = model.ensureLiveActivityStartedForActiveSession(overrideState: .starting)
            guard liveActive else {
                if !isInForeground {
                    return .needsForeground(liveActivitiesEnabled: model.areLiveActivitiesEnabled)
                }
                model.scheduleForegroundAutoStartRecording(feature: targetFeature)
                return .scheduledAfterForegroundReturn
            }
            model.session.markAudioIntentStartupWindow()
            let resumed = await model.session.resume()
            if model.session.isUsingMicrophone && !model.hasActiveLiveActivity {
                model.session.cancel()
                model.ensureLiveActivityStartedForActiveSession(overrideState: .idle)
                if !isInForeground {
                    return .needsForeground(liveActivitiesEnabled: model.areLiveActivitiesEnabled)
                }
                model.scheduleForegroundAutoStartRecording(feature: targetFeature)
                return .scheduledAfterForegroundReturn
            }
            if resumed || model.session.state == .recording {
                model.ensureLiveActivityStartedForActiveSession()
                return .started
            }
            if case .failed(let problem) = model.session.state {
                model.ensureLiveActivityStartedForActiveSession()
                throw BridgeError.recordingFailed(VoxtErrorDisplay.message(for: problem.message))
            }
            if model.session.state == .paused {
                // Restore the paused Live Activity rather than ending it to `.idle` when resume fails.
                model.ensureLiveActivityStartedForActiveSession()
                if let resumeProblem = model.session.lastResumeProblem {
                    throw BridgeError.recordingFailed(VoxtErrorDisplay.message(for: resumeProblem.message))
                }
                throw BridgeError.recordingFailed(L("Voxt could not start recording."))
            }
            model.ensureLiveActivityStartedForActiveSession(overrideState: .idle)
            throw BridgeError.recordingFailed(L("Voxt could not start recording."))
        }

        if !model.session.isBusy {
            model.session.feature = targetFeature
        }
        // Start the Live Activity immediately on frame 0 before touching AVAudioSession.
        let liveActive = model.ensureLiveActivityStartedForActiveSession(overrideState: .starting)
        guard liveActive else {
            if !isInForeground {
                return .needsForeground(liveActivitiesEnabled: model.areLiveActivitiesEnabled)
            }
            model.scheduleForegroundAutoStartRecording(feature: targetFeature)
            return .scheduledAfterForegroundReturn
        }

        model.session.markAudioIntentStartupWindow()
        await model.session.start()

        // Post-start hard guard: never return from AudioRecordingIntent with mic active & no Live Activity.
        if model.session.isUsingMicrophone && !model.hasActiveLiveActivity {
            model.session.cancel()
            model.ensureLiveActivityStartedForActiveSession(overrideState: .idle)
            if !isInForeground {
                return .needsForeground(liveActivitiesEnabled: model.areLiveActivitiesEnabled)
            }
            model.scheduleForegroundAutoStartRecording(feature: targetFeature)
            return .scheduledAfterForegroundReturn
        }

        // If Siri's dismissal momentarily interrupted the newly started session, wait up to ~600ms
        // while AudioRecordingIntent privilege is active so auto-resume completes before perform() returns
        // (preserving the 8b217e644 invariant: never fail Siri on momentary dismissal interruption).
        if model.session.state == .paused && model.session.pausedByInterruption {
            let resumeDeadline = ContinuousClock.now + .milliseconds(600)
            while model.session.state == .paused
                    && model.session.pausedByInterruption
                    && ContinuousClock.now < resumeDeadline {
                try? await Task.sleep(for: .milliseconds(50))
            }
            if model.session.isUsingMicrophone && !model.hasActiveLiveActivity {
                model.session.cancel()
                model.ensureLiveActivityStartedForActiveSession(overrideState: .idle)
                if !isInForeground {
                    return .needsForeground(liveActivitiesEnabled: model.areLiveActivitiesEnabled)
                }
                model.scheduleForegroundAutoStartRecording(feature: targetFeature)
                return .scheduledAfterForegroundReturn
            }
        }

        if model.session.state == .recording || model.session.state == .starting || (model.session.state == .paused && model.session.pausedByInterruption) {
            model.ensureLiveActivityStartedForActiveSession()
            return .started
        }
        if case .failed(let problem) = model.session.state {
            model.ensureLiveActivityStartedForActiveSession()
            throw BridgeError.recordingFailed(VoxtErrorDisplay.message(for: problem.message))
        }
        model.ensureLiveActivityStartedForActiveSession(overrideState: .idle)
        throw BridgeError.recordingFailed(L("Voxt could not start recording."))
    }

    public func toggleRecordingForAudioIntent(isInForeground: Bool) async throws -> (outcome: IntentStartOutcome, isRecording: Bool) {
        let model = activeModel(markUsed: true)
        if model.session.state == .recording {
            model.session.stop()
            return (.started, false)
        }
        let outcome = try await startRecordingForAudioIntent(isInForeground: isInForeground)
        return (outcome, outcome == .started)
    }

    /// Starts (or resumes) a background recording unless one is already actively recording.
    public func startRecording(feature: Feature? = nil) async throws -> Bool {
        let model = activeModel(markUsed: true)
        if model.session.state == .recording {
            model.ensureLiveActivityStartedForActiveSession()
            return true
        }
        if model.session.state == .paused {
            await model.session.resume()
            if model.session.state == .recording {
                model.ensureLiveActivityStartedForActiveSession()
                return true
            }
            if case .failed(let problem) = model.session.state {
                throw BridgeError.recordingFailed(VoxtErrorDisplay.message(for: problem.message))
            }
            return false
        }
        if !model.session.isBusy {
            model.session.feature = feature ?? .transcribe
        }
        // Start the Live Activity immediately on frame 0 before awaiting AVAudioSession
        // retries (Apple requires AudioRecordingIntent to activate a Live Activity right away).
        model.ensureLiveActivityStartedForActiveSession(overrideState: .starting)
        await model.session.start()
        if model.session.state == .recording || model.session.state == .starting {
            model.ensureLiveActivityStartedForActiveSession()
            return true
        }
        if case .failed(let problem) = model.session.state {
            model.ensureLiveActivityStartedForActiveSession()
            throw BridgeError.recordingFailed(VoxtErrorDisplay.message(for: problem.message))
        }
        model.ensureLiveActivityStartedForActiveSession(overrideState: .idle)
        return false
    }

    /// Stops the active or paused recording and begins transcription.
    public func stopRecording() -> Bool {
        let model = activeModel(markUsed: true)
        guard model.session.state == .recording || model.session.state == .paused else {
            return false
        }
        model.session.stop()
        return true
    }

    /// Stops an active/paused recording and waits up to `timeoutSeconds` for the saved transcript
    /// entity so downstream Shortcuts / AI actions can chain directly without polling.
    public func stopRecordingAndAwaitTranscript(timeoutSeconds: Double = 25) async throws -> RecordingSnapshot? {
        let model = activeModel(markUsed: true)
        let previousLatestID = model.historyStore.page(limit: 1, offset: 0).entries.first?.id
        guard model.session.state == .recording || model.session.state == .paused else {
            return nil
        }
        model.session.stop()
        let deadline = Date().addingTimeInterval(max(0.2, timeoutSeconds))
        while Date() < deadline {
            switch model.session.state {
            case .done:
                model.ingestPendingKeyboardHistory()
                if let entryID = model.session.currentEntryID,
                   let entry = model.historyStore.entry(id: entryID) {
                    return Self.recordingSnapshot(from: entry, in: model)
                }
                if let latest = model.historyStore.page(limit: 1, offset: 0).entries.first,
                   latest.id != previousLatestID {
                    return Self.recordingSnapshot(from: latest, in: model)
                }
                return nil
            case .idle:
                model.ingestPendingKeyboardHistory()
                if let latest = model.historyStore.page(limit: 1, offset: 0).entries.first,
                   latest.id != previousLatestID {
                    return Self.recordingSnapshot(from: latest, in: model)
                }
                return nil
            case .failed(let problem):
                throw BridgeError.recordingFailed(VoxtErrorDisplay.message(for: problem.message))
            case .starting, .recording, .paused, .recognizing, .composing:
                try? await Task.sleep(for: .milliseconds(100))
            }
        }
        throw BridgeError.timeoutWaitingForTranscript
    }

    /// Pauses if recording, or resumes if paused.
    public func pauseOrResumeRecording() async throws -> RecordingStatusSnapshot {
        let model = activeModel(markUsed: true)
        switch model.session.state {
        case .recording:
            model.session.pause()
            return recordingStatus()
        case .paused:
            let resumed = await model.session.resume()
            if case .failed(let problem) = model.session.state {
                throw BridgeError.recordingFailed(VoxtErrorDisplay.message(for: problem.message))
            }
            if !resumed, let resumeProblem = model.session.lastResumeProblem {
                throw BridgeError.recordingFailed(VoxtErrorDisplay.message(for: resumeProblem.message))
            }
            return recordingStatus()
        default:
            return recordingStatus()
        }
    }

    /// Direct main-app handler for Lock Screen / Dynamic Island Pause/Resume button
    /// (runs inside `AudioRecordingIntent` privilege instead of fire-and-forget Darwin IPC).
    public func togglePauseResumeForLiveActivity() async {
        let model = activeModel(markUsed: true)
        switch model.session.state {
        case .recording:
            model.session.pause()
            _ = model.ensureLiveActivityStartedForActiveSession()
        case .paused:
            model.session.markAudioIntentStartupWindow()
            _ = await model.session.resume()
            _ = model.ensureLiveActivityStartedForActiveSession()
        case .idle, .done, .failed:
            _ = model.ensureLiveActivityStartedForActiveSession(overrideState: .idle)
        case .starting, .recognizing, .composing:
            _ = model.ensureLiveActivityStartedForActiveSession()
        }
    }

    /// Direct main-app handler for Lock Screen / Dynamic Island Stop button.
    /// Returns `false` when no active recording session exists (killed-app orphan) so the
    /// caller can dismiss orphaned Live Activities directly.
    @discardableResult
    public func stopFromLiveActivity() async -> Bool {
        let model = activeModel(markUsed: true)
        switch model.session.state {
        case .starting, .recording, .paused:
            model.session.stop()
            _ = model.ensureLiveActivityStartedForActiveSession()
            return true
        case .recognizing, .composing:
            _ = model.ensureLiveActivityStartedForActiveSession()
            return true
        case .idle, .done, .failed:
            _ = model.ensureLiveActivityStartedForActiveSession(overrideState: .idle)
            return false
        }
    }

    /// Direct main-app handler for Lock Screen / Dynamic Island Cancel button.
    /// Returns `false` when no active recording session exists (killed-app orphan).
    @discardableResult
    public func cancelFromLiveActivity() async -> Bool {
        let model = activeModel(markUsed: true)
        if model.session.isBusy {
            model.session.cancel()
            _ = model.ensureLiveActivityStartedForActiveSession(overrideState: .idle)
            return true
        }
        _ = model.ensureLiveActivityStartedForActiveSession(overrideState: .idle)
        return false
    }

    /// Cancels the active session if busy.
    public func cancelRecording() -> Bool {
        let model = activeModel(markUsed: true)
        let state = model.session.state
        guard state != .idle && state != .done else {
            return false
        }
        model.session.cancel()
        return true
    }

    /// Toggles the active Voxt recording: starts if idle/paused, stops and transcribes if recording.
    /// Returns `true` when recording is now active, `false` when recording was stopped.
    public func toggleRecording() async throws -> Bool {
        let model = activeModel(markUsed: true)
        if model.session.state == .recording {
            model.session.stop()
            return false
        }
        return try await startRecording()
    }

    // MARK: - Layer 2: Query & N:M Graph Traversal

    public func latestTranscript() -> RecordingSnapshot? {
        recentRecordings(limit: 1).first
    }

    public func allRecordings(limit: Int = 500) -> [RecordingSnapshot] {
        recentRecordings(limit: max(1, limit))
    }

    public func recentRecordings(limit: Int = 10) -> [RecordingSnapshot] {
        let model = activeModel()
        model.ingestPendingKeyboardHistory()
        let page = model.historyStore.page(limit: max(1, limit), offset: 0)
        return Self.recordingSnapshots(from: page.entries, in: model)
    }

    public func recordings(ids: [UUID]) -> [RecordingSnapshot] {
        let model = activeModel()
        model.ingestPendingKeyboardHistory()
        let entries = ids.compactMap { model.historyStore.entry(id: $0) }
        return Self.recordingSnapshots(from: entries, in: model)
    }

    public func searchRecordings(query: String, limit: Int = 15) -> [RecordingSnapshot] {
        let model = activeModel()
        model.ingestPendingKeyboardHistory()
        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
        let page = model.historyStore.page(search: trimmed, limit: max(1, limit), offset: 0)
        return Self.recordingSnapshots(from: page.entries, in: model)
    }

    public func latestSummary() -> SummarySnapshot? {
        recentSummaries(limit: 1).first
    }

    public func allSummaries(limit: Int = 500) -> [SummarySnapshot] {
        recentSummaries(limit: max(1, limit))
    }

    public func recentSummaries(limit: Int = 10) -> [SummarySnapshot] {
        let model = activeModel()
        let page = model.historyStore.artifactPage(kind: .summary, limit: max(1, limit), offset: 0)
        return page.artifacts.map(Self.summarySnapshot(from:))
    }

    public func summaries(ids: [UUID]) -> [SummarySnapshot] {
        let model = activeModel()
        return ids.compactMap { id in
            guard let artifact = model.historyStore.artifact(id: id), artifact.kind == .summary else {
                return nil
            }
            return Self.summarySnapshot(from: artifact)
        }
    }

    public func searchSummaries(query: String, limit: Int = 15) -> [SummarySnapshot] {
        let model = activeModel()
        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
        let page = model.historyStore.artifactPage(kind: .summary, search: trimmed, limit: max(1, limit), offset: 0)
        return page.artifacts.map(Self.summarySnapshot(from:))
    }

    /// Traverses Summary -> surviving source recordings in chronological order.
    public func recordingsForSummary(id: UUID) throws -> [RecordingSnapshot] {
        let model = activeModel(markUsed: true)
        model.ingestPendingKeyboardHistory()
        guard let artifact = model.historyStore.artifact(id: id), artifact.kind == .summary else {
            throw BridgeError.summaryNotFound(id)
        }
        let entries = artifact.sourceRecordingIDs
            .compactMap { model.historyStore.entry(id: $0) }
            .sorted { $0.date < $1.date }
        return Self.recordingSnapshots(from: entries, in: model)
    }

    /// Traverses Recording -> all standalone summaries linked to it.
    public func summariesForRecording(id: UUID) -> [SummarySnapshot] {
        let model = activeModel(markUsed: true)
        return model.historyStore
            .artifacts(forRecordingID: id, kind: .summary)
            .map(Self.summarySnapshot(from:))
    }

    /// Composable primitive: filters recordings by optional keyword and optional date bounds.
    public func findRecordings(
        query: String? = nil,
        since startDate: Date? = nil,
        until endDate: Date? = nil,
        limit: Int = 20
    ) -> [RecordingSnapshot] {
        let model = activeModel()
        model.ingestPendingKeyboardHistory()
        let trimmed = query?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let cap = max(1, limit)
        let fetchLimit = (startDate != nil || endDate != nil) ? max(cap * 5, 100) : cap
        let entries = model.historyStore.page(search: trimmed, limit: fetchLimit, offset: 0).entries
        let filtered = entries.filter { entry in
            Self.date(entry.date, isWithin: startDate, until: endDate)
        }
        return Self.recordingSnapshots(from: Array(filtered.prefix(cap)), in: model)
    }

    /// Composable primitive: filters summaries by optional keyword and optional date bounds.
    public func findSummaries(
        query: String? = nil,
        since startDate: Date? = nil,
        until endDate: Date? = nil,
        limit: Int = 20
    ) -> [SummarySnapshot] {
        let model = activeModel()
        let trimmed = query?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let cap = max(1, limit)
        let fetchLimit = (startDate != nil || endDate != nil) ? max(cap * 5, 100) : cap
        let artifacts = model.historyStore.artifactPage(kind: .summary, search: trimmed, limit: fetchLimit, offset: 0).artifacts
        let filtered = artifacts.filter { art in
            Self.date(art.updatedAt, isWithin: startDate, until: endDate)
                || Self.date(art.createdAt, isWithin: startDate, until: endDate)
        }
        return Array(filtered.prefix(cap)).map(Self.summarySnapshot(from:))
    }

    // MARK: - Layer 3: N:M Synthesis

    public func summarizeLatestRecording() async throws -> SummarySnapshot {
        let model = activeModel(markUsed: true)
        model.ingestPendingKeyboardHistory()
        guard let latest = model.historyStore.page(limit: 1, offset: 0).entries.first else {
            throw BridgeError.noRecordings
        }
        let artifact = try await model.generateMeetingSummary(for: latest)
        onSpotlightIndexUpdated?()
        return Self.summarySnapshot(from: artifact)
    }

    /// Composable N:M primitive: synthesizes 1..N recordings in chronological order with an optional custom instruction.
    public func summarizeRecordings(ids: [UUID], instruction: String? = nil) async throws -> SummarySnapshot {
        let model = activeModel(markUsed: true)
        model.ingestPendingKeyboardHistory()
        var seen = Set<UUID>()
        let entries = ids.compactMap { id -> HistoryEntry? in
            guard seen.insert(id).inserted else { return nil }
            return model.historyStore.entry(id: id)
        }.sorted { $0.date < $1.date }
        guard !entries.isEmpty else {
            throw BridgeError.noRecordings
        }
        let options = AppModel.SummaryRegenerateOptions(
            instruction: instruction?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        )
        let artifact: HistoryArtifact
        if entries.count == 1 {
            artifact = try await model.generateMeetingSummary(for: entries[0], options: options)
        } else {
            artifact = try await model.combineHistorySummaries(entries, options: options)
        }
        onSpotlightIndexUpdated?()
        return Self.summarySnapshot(from: artifact)
    }

    /// Composable recursive N:M primitive: combines 2..N summaries into a higher-level rollup
    /// (daily -> weekly -> monthly). For 1 summary with an instruction, regenerates a new summary
    /// view from it; for 1 summary with no instruction, returns it directly.
    public func combineSummaries(ids: [UUID], instruction: String? = nil) async throws -> SummarySnapshot {
        let model = activeModel(markUsed: true)
        var seen = Set<UUID>()
        let artifacts = ids.compactMap { id -> HistoryArtifact? in
            guard seen.insert(id).inserted,
                  let artifact = model.historyStore.artifact(id: id),
                  artifact.kind == .summary else {
                return nil
            }
            return artifact
        }.sorted { $0.createdAt < $1.createdAt }
        guard !artifacts.isEmpty else {
            throw BridgeError.noSummaries
        }
        let trimmedInstruction = instruction?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        if artifacts.count == 1 && trimmedInstruction.isEmpty {
            return Self.summarySnapshot(from: artifacts[0])
        }
        let options = AppModel.SummaryRegenerateOptions(instruction: trimmedInstruction)
        let combined = try await model.combineArtifacts(artifacts, options: options)
        onSpotlightIndexUpdated?()
        return Self.summarySnapshot(from: combined)
    }

    /// Summarizes all recordings captured since local midnight into a single summary artifact
    /// (solo summary when 1 recording exists today, merged N:M summary when 2 or more exist).
    public func summarizeTodayRecordings() async throws -> SummarySnapshot {
        let model = activeModel(markUsed: true)
        model.ingestPendingKeyboardHistory()
        let startOfToday = Calendar.current.startOfDay(for: Date())
        let page = model.historyStore.page(limit: 50, offset: 0)
        let todays = page.entries.filter { $0.date >= startOfToday }
        guard !todays.isEmpty else {
            throw BridgeError.noRecordingsToday
        }
        let artifact: HistoryArtifact
        if todays.count == 1 {
            artifact = try await model.generateMeetingSummary(for: todays[0])
        } else {
            artifact = try await model.combineHistorySummaries(todays)
        }
        onSpotlightIndexUpdated?()
        return Self.summarySnapshot(from: artifact)
    }

    // MARK: - Layer 4: Arbitrary-Context Voice Memory Q&A

    /// Asks a question grounded in ALL explicitly supplied recordings/summaries AND/OR every
    /// matching recording/summary inside the optional keyword and date bounds (never stops at
    /// only the newest summary). Never silently falls back to unrelated history when empty.
    public func askContext(
        recordingIDs: [UUID] = [],
        summaryIDs: [UUID] = [],
        query: String? = nil,
        since startDate: Date? = nil,
        until endDate: Date? = nil,
        question: String
    ) async throws -> String {
        let trimmedQuestion = question.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedQuestion.isEmpty else {
            throw BridgeError.emptyQuestion
        }
        let model = activeModel(markUsed: true)
        model.ingestPendingKeyboardHistory()

        let hasExplicitTargets = !recordingIDs.isEmpty || !summaryIDs.isEmpty
        var seenSummaries = Set<UUID>()
        var matchedSummaries: [HistoryArtifact] = []
        for id in summaryIDs where seenSummaries.insert(id).inserted {
            if let art = model.historyStore.artifact(id: id), art.kind == .summary {
                matchedSummaries.append(art)
            }
        }

        var seenEntries = Set<UUID>()
        var matchedEntries: [HistoryEntry] = []
        for id in recordingIDs where seenEntries.insert(id).inserted {
            if let rec = model.historyStore.entry(id: id) {
                matchedEntries.append(rec)
            }
        }

        let trimmedQuery = query?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        if !hasExplicitTargets || !trimmedQuery.isEmpty || startDate != nil || endDate != nil {
            let summaries = model.historyStore
                .artifactPage(kind: .summary, search: trimmedQuery, limit: 100, offset: 0)
                .artifacts
                .filter { art in
                    Self.date(art.updatedAt, isWithin: startDate, until: endDate)
                        || Self.date(art.createdAt, isWithin: startDate, until: endDate)
                }
            for art in summaries where seenSummaries.insert(art.id).inserted {
                matchedSummaries.append(art)
            }

            let entries = model.historyStore
                .page(search: trimmedQuery, limit: 150, offset: 0)
                .entries
                .filter { entry in
                    Self.date(entry.date, isWithin: startDate, until: endDate)
                }
            for rec in entries where seenEntries.insert(rec.id).inserted {
                matchedEntries.append(rec)
            }
        }

        guard !matchedSummaries.isEmpty || !matchedEntries.isEmpty else {
            throw BridgeError.noRecentMemory
        }

        let coveredRecordingIDs = Set(matchedSummaries.flatMap(\.sourceRecordingIDs))
        let unlinkedEntries = matchedEntries
            .filter { !coveredRecordingIDs.contains($0.id) }
            .sorted { $0.date < $1.date }
        let sortedSummaries = matchedSummaries.sorted { $0.createdAt < $1.createdAt }

        let dateFmt = DateFormatter()
        dateFmt.dateStyle = .short
        dateFmt.timeStyle = .short

        var contextBlocks: [String] = []
        for art in sortedSummaries {
            let header = "[Summary: \(art.displayTitle) (\(dateFmt.string(from: art.createdAt)))]"
            let md = Self.summarySnapshot(from: art).formattedMarkdown
            if !md.isEmpty {
                contextBlocks.append("\(header)\n\(md)")
            }
        }
        let entriesToInclude = unlinkedEntries.isEmpty && sortedSummaries.isEmpty
            ? matchedEntries.sorted { $0.date < $1.date }
            : unlinkedEntries
        for rec in entriesToInclude {
            let text = Self.effectiveText(from: rec)
            if text.isEmpty { continue }
            let label = rec.title.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                ? "Recording"
                : rec.title
            contextBlocks.append("[Recording: \(label) (\(dateFmt.string(from: rec.date)))]\n\(text)")
        }
        // If summaries matched without body text, include linked recordings as fallback.
        if contextBlocks.isEmpty {
            for rec in matchedEntries.sorted(by: { $0.date < $1.date }) {
                let text = Self.effectiveText(from: rec)
                if !text.isEmpty {
                    contextBlocks.append("[Recording (\(dateFmt.string(from: rec.date)))]\n\(text)")
                }
            }
        }
        guard !contextBlocks.isEmpty else {
            throw BridgeError.noRecentMemory
        }

        let combinedTranscript = Self.capContext(contextBlocks.joined(separator: "\n\n---\n\n"), limit: Self.maxContextCharacters)
        guard let resolved = model.settings.resolvedLLMForSummary(keys: model.keys) else {
            throw CoreError(code: CoreError.config, message: L("No language model configured for summaries."))
        }
        let primarySummary = sortedSummaries.count == 1 ? sortedSummaries[0] : nil
        let req = MeetingFollowUpRequest(
            segments: nil,
            transcript: combinedTranscript,
            speakerNames: nil,
            summaryTitle: primarySummary?.displayTitle,
            summaryBody: primarySummary?.summary.body,
            takeaways: primarySummary?.summary.takeaways,
            todos: primarySummary?.summary.todos,
            history: nil,
            question: trimmedQuestion,
            mainLanguage: model.settings.mainLanguage(),
            provider: resolved.provider
        )
        let res = try await model.core.followUpMeeting(req)
        if let rotated = res.rotatedKey, !rotated.isEmpty {
            try? model.keys.setKey(rotated, for: resolved.keyAccount)
        }
        return res.answer
    }

    /// Asks a question grounded ONLY in summaries/recordings within the last `hours`.
    public func askRecentMemory(hours: Int, question: String) async throws -> String {
        let end = Date()
        let start = end.addingTimeInterval(-Double(max(1, hours)) * 3600)
        return try await askRecentMemory(since: start, until: end, question: question)
    }

    /// Asks a question grounded in ALL summaries/recordings within `startDate...endDate`.
    public func askRecentMemory(since startDate: Date, until endDate: Date = Date(), question: String) async throws -> String {
        try await askContext(since: startDate, until: endDate, question: question)
    }

    public func askSummary(id: UUID?, question: String) async throws -> String {
        let trimmedQuestion = question.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedQuestion.isEmpty else {
            throw BridgeError.emptyQuestion
        }
        let model = activeModel(markUsed: true)
        let target: HistoryArtifact
        if let id {
            guard let found = model.historyStore.artifact(id: id), found.kind == .summary else {
                throw BridgeError.summaryNotFound(id)
            }
            target = found
        } else {
            guard let latest = model.historyStore.artifactPage(kind: .summary, limit: 1, offset: 0).artifacts.first else {
                throw BridgeError.noSummaries
            }
            target = latest
        }
        let result = try await model.askArtifactFollowUp(for: target, question: trimmedQuestion)
        return result.answer
    }

    // MARK: - Layer 5: Text Process Engine

    /// Runs arbitrary text through the user's configured Voxt language model, dictionary, and
    /// writing rules so external AIs / Shortcuts can reuse Voxt's voice cleanup, translation,
    /// rewrite, or custom prompt transforms.
    public func processText(
        _ text: String,
        mode: TextProcessMode = .clean,
        instruction: String? = nil,
        targetLanguage: String? = nil
    ) async throws -> String {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            throw BridgeError.emptyText
        }
        let model = activeModel(markUsed: true)
        var snapshot = model.settings
        let trimmedInstruction = instruction?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let trimmedTarget = targetLanguage?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""

        let req: ProcessRequest
        switch mode {
        case .clean:
            snapshot.transcribe.cleanup = true
            req = VoiceSession.request(feature: .transcribe, speech: trimmed, source: "", turns: [], settings: snapshot, keys: model.keys)
        case .translate:
            snapshot.translate.cleanup = true
            if !trimmedTarget.isEmpty {
                snapshot.translate.targetLanguage = trimmedTarget
            }
            req = VoiceSession.request(feature: .translate, speech: "", source: trimmed, turns: [], settings: snapshot, keys: model.keys)
        case .rewrite:
            snapshot.rewrite.cleanup = true
            let rewriteInstruction = trimmedInstruction.isEmpty ? "Polish and improve clarity." : trimmedInstruction
            req = VoiceSession.request(feature: .rewrite, speech: rewriteInstruction, source: trimmed, turns: [], settings: snapshot, keys: model.keys)
        case .custom:
            snapshot.rewrite.cleanup = true
            let customInstruction = trimmedInstruction.isEmpty ? "Clean up and structure clearly." : trimmedInstruction
            req = VoiceSession.request(feature: .rewrite, speech: customInstruction, source: trimmed, turns: [], settings: snapshot, keys: model.keys)
        }
        let keyAccount = KeyAccount.languageModel(snapshot.languageModel.preset)
        let result = try await model.core.process(req)
        if let rotated = result.rotatedKey, !rotated.isEmpty {
            try? model.keys.setKey(rotated, for: keyAccount)
        }
        return result.text
    }

    // MARK: - Layer 6: Dynamic MCP Dispatch

    public func connectedConnectors(query: String? = nil) -> [ConnectorSnapshot] {
        let model = activeModel()
        let trimmed = query?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        return model.connectedConnectors
            .filter { cfg in
                guard !trimmed.isEmpty else { return true }
                return model.localizedConnectorName(cfg).lowercased().contains(trimmed)
                    || cfg.id.lowercased().contains(trimmed)
                    || cfg.kind.lowercased().contains(trimmed)
            }
            .map { Self.connectorSnapshot(from: $0, in: model) }
    }

    public func connectors(ids: [String]) -> [ConnectorSnapshot] {
        let wanted = Set(ids.map { $0.lowercased() })
        return connectedConnectors().filter { wanted.contains($0.id.lowercased()) }
    }

    /// Sends any Voxt summary to any connected built-in or custom MCP connector and returns
    /// the created URL (if provided) or a confirmation string.
    public func sendSummaryToConnector(
        summaryID: UUID,
        connectorID: String,
        scope: KotoMCPContentScope? = nil
    ) async throws -> String {
        let model = activeModel(markUsed: true)
        guard let artifact = model.historyStore.artifact(id: summaryID), artifact.kind == .summary else {
            throw BridgeError.summaryNotFound(summaryID)
        }
        guard let config = model.connector(id: connectorID), config.connected else {
            throw BridgeError.connectorNotFound(connectorID)
        }
        let (receipt, _) = try await model.sendArtifactToConnector(
            artifact: artifact,
            connectorID: config.id,
            scopeOverride: scope
        )
        return receipt.url ?? "Sent to \(receipt.connectorName)"
    }

    /// Sends any Voxt recording to any connected built-in or custom MCP connector and returns
    /// the created URL (if provided) or a confirmation string.
    public func sendRecordingToConnector(
        recordingID: UUID,
        connectorID: String,
        scope: KotoMCPContentScope? = nil
    ) async throws -> String {
        let model = activeModel(markUsed: true)
        model.ingestPendingKeyboardHistory()
        guard let entry = model.historyStore.entry(id: recordingID) else {
            throw BridgeError.recordingNotFound(recordingID)
        }
        guard let config = model.connector(id: connectorID), config.connected else {
            throw BridgeError.connectorNotFound(connectorID)
        }
        let (receipt, _) = try await model.sendEntryToConnector(
            entry: entry,
            connectorID: config.id,
            scopeOverride: scope
        )
        return receipt.url ?? "Sent to \(receipt.connectorName)"
    }

    // MARK: - Helpers

    private static func date(_ value: Date, isWithin startDate: Date?, until endDate: Date?) -> Bool {
        if let startDate, let endDate {
            let lo = min(startDate, endDate)
            let hi = max(startDate, endDate)
            return value >= lo && value <= hi
        }
        if let startDate, value < startDate { return false }
        if let endDate, value > endDate { return false }
        return true
    }

    private static func capContext(_ text: String, limit: Int) -> String {
        guard text.count > limit else { return text }
        let suffix = text.suffix(limit)
        return "[Earlier context trimmed]\n" + String(suffix)
    }

    private static func effectiveText(from entry: HistoryEntry) -> String {
        let cleanedResult = entry.result.trimmingCharacters(in: .whitespacesAndNewlines)
        return cleanedResult.isEmpty ? entry.speech.trimmingCharacters(in: .whitespacesAndNewlines) : cleanedResult
    }

    private static func recordingSnapshots(from entries: [HistoryEntry], in model: AppModel) -> [RecordingSnapshot] {
        guard !entries.isEmpty else { return [] }
        let counts = model.historyStore.artifactCounts(forRecordingIDs: entries.map(\.id), kind: .summary)
        return entries.map { entry in
            recordingSnapshot(from: entry, summaryCount: counts[entry.id] ?? 0)
        }
    }

    private static func recordingSnapshot(from entry: HistoryEntry, in model: AppModel) -> RecordingSnapshot {
        let count = model.historyStore.artifactCounts(forRecordingIDs: [entry.id], kind: .summary)[entry.id] ?? 0
        return recordingSnapshot(from: entry, summaryCount: count)
    }

    private static func recordingSnapshot(from entry: HistoryEntry, summaryCount: Int) -> RecordingSnapshot {
        let text = effectiveText(from: entry)
        let raw = entry.speech.trimmingCharacters(in: .whitespacesAndNewlines)
        return RecordingSnapshot(
            id: entry.id,
            title: entry.title,
            text: text,
            rawSpeech: raw.isEmpty ? text : raw,
            date: entry.date,
            seconds: entry.seconds,
            feature: entry.feature.rawValue,
            summaryCount: summaryCount
        )
    }

    private static func summarySnapshot(from artifact: HistoryArtifact) -> SummarySnapshot {
        SummarySnapshot(
            id: artifact.id,
            title: artifact.displayTitle,
            body: artifact.summary.body,
            takeaways: artifact.summary.takeaways,
            todos: artifact.summary.todos,
            createdAt: artifact.createdAt,
            updatedAt: artifact.updatedAt,
            seconds: artifact.seconds,
            sourceRecordingIDs: artifact.sourceRecordingIDs
        )
    }

    private static func connectorSnapshot(from config: KotoMCPServerConfig, in model: AppModel) -> ConnectorSnapshot {
        ConnectorSnapshot(
            id: config.id,
            name: model.localizedConnectorName(config),
            kind: config.kind,
            endpoint: config.endpoint,
            defaultTool: config.resolvedTool?.name ?? "",
            autoSaveEnabled: model.isAutoSendEnabled(forConnectorID: config.id)
        )
    }
}
