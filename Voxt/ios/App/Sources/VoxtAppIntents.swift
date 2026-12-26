import AppIntents
import CoreSpotlight
import CoreTransferable
import Foundation
import KotoSessionKit
import UniformTypeIdentifiers
import VoxtKit
import VoxtUI

// MARK: - First-Class Entities (with full @Property, Transferable, and EntityPropertyQuery)

@available(iOS 18.0, *)
struct VoxtSummaryEntity: IndexedEntity, Transferable, URLRepresentableEntity {
    static var typeDisplayRepresentation: TypeDisplayRepresentation = "Voxt Summary"
    static var defaultQuery = VoxtSummaryEntityQuery()
    static var urlRepresentation: URLRepresentation {
        "voxt://summary/\(\.$identifier)"
    }

    var id: UUID

    @Property(title: "ID")
    var identifier: String

    @Property(title: "Title")
    var title: String

    @Property(title: "Summary")
    var bodyText: String

    @Property(title: "Markdown")
    var markdown: String

    @Property(title: "Takeaways")
    var takeaways: [String]

    @Property(title: "Action Items")
    var todos: [String]

    @Property(title: "Created At")
    var createdAt: Date

    @Property(title: "Updated At")
    var updatedAt: Date

    @Property(title: "Duration (s)")
    var seconds: Double

    @Property(title: "Source Count")
    var sourceCount: Int

    static var transferRepresentation: some TransferRepresentation {
        ProxyRepresentation(exporting: \.markdown)
    }

    init(snapshot: VoxtSystemIntentBridge.SummarySnapshot) {
        self.id = snapshot.id
        self.identifier = snapshot.id.uuidString
        self.title = snapshot.title
        self.bodyText = snapshot.body
        self.markdown = snapshot.formattedMarkdown
        self.takeaways = snapshot.takeaways
        self.todos = snapshot.todos
        self.createdAt = snapshot.createdAt
        self.updatedAt = snapshot.updatedAt
        self.seconds = snapshot.seconds
        self.sourceCount = snapshot.sourceCount
    }

    var displayRepresentation: DisplayRepresentation {
        let subtitle = bodyText.trimmingCharacters(in: .whitespacesAndNewlines)
        return DisplayRepresentation(
            title: "\(title)",
            subtitle: subtitle.isEmpty ? nil : "\(String(subtitle.prefix(120)))"
        )
    }

    var attributeSet: CSSearchableItemAttributeSet {
        let attributes = CSSearchableItemAttributeSet(contentType: .text)
        attributes.title = title
        attributes.contentDescription = bodyText
        attributes.textContent = markdown
        attributes.contentModificationDate = updatedAt
        return attributes
    }
}

@available(iOS 18.0, *)
struct VoxtSummaryEntityQuery: EntityPropertyQuery, EntityStringQuery {
    typealias ComparatorMappingType = @Sendable (VoxtSummaryEntity) -> Bool

    static let properties = QueryProperties {
        Property(\VoxtSummaryEntity.$title) {
            ContainsComparator { needle in { $0.title.localizedCaseInsensitiveContains(needle) } }
            EqualToComparator { value in { $0.title.caseInsensitiveCompare(value) == .orderedSame } }
        }
        Property(\VoxtSummaryEntity.$bodyText) {
            ContainsComparator { needle in { $0.bodyText.localizedCaseInsensitiveContains(needle) } }
        }
        Property(\VoxtSummaryEntity.$createdAt) {
            GreaterThanComparator { date in { $0.createdAt > date } }
            GreaterThanOrEqualToComparator { date in { $0.createdAt >= date } }
            LessThanComparator { date in { $0.createdAt < date } }
            LessThanOrEqualToComparator { date in { $0.createdAt <= date } }
        }
        Property(\VoxtSummaryEntity.$updatedAt) {
            GreaterThanComparator { date in { $0.updatedAt > date } }
            GreaterThanOrEqualToComparator { date in { $0.updatedAt >= date } }
            LessThanComparator { date in { $0.updatedAt < date } }
            LessThanOrEqualToComparator { date in { $0.updatedAt <= date } }
        }
        Property(\VoxtSummaryEntity.$seconds) {
            GreaterThanComparator { value in { $0.seconds > value } }
            LessThanComparator { value in { $0.seconds < value } }
        }
        Property(\VoxtSummaryEntity.$sourceCount) {
            EqualToComparator { value in { $0.sourceCount == value } }
            GreaterThanOrEqualToComparator { value in { $0.sourceCount >= value } }
            LessThanOrEqualToComparator { value in { $0.sourceCount <= value } }
        }
    }

    static let sortingOptions = SortingOptions {
        SortableBy(\VoxtSummaryEntity.$createdAt)
        SortableBy(\VoxtSummaryEntity.$updatedAt)
        SortableBy(\VoxtSummaryEntity.$seconds)
        SortableBy(\VoxtSummaryEntity.$sourceCount)
        SortableBy(\VoxtSummaryEntity.$title)
    }

    func entities(for identifiers: [UUID]) async throws -> [VoxtSummaryEntity] {
        await MainActor.run {
            VoxtSystemIntentBridge.shared.summaries(ids: identifiers).map(VoxtSummaryEntity.init(snapshot:))
        }
    }

    func entities(matching string: String) async throws -> [VoxtSummaryEntity] {
        await MainActor.run {
            VoxtSystemIntentBridge.shared.searchSummaries(query: string, limit: 25).map(VoxtSummaryEntity.init(snapshot:))
        }
    }

    func entities(
        matching comparators: [ComparatorMappingType],
        mode: ComparatorMode,
        sortedBy: [EntityQuerySort<VoxtSummaryEntity>],
        limit: Int?
    ) async throws -> [VoxtSummaryEntity] {
        let all = await MainActor.run {
            VoxtSystemIntentBridge.shared.allSummaries(limit: 500).map(VoxtSummaryEntity.init(snapshot:))
        }
        var filtered = all.filter { entity in
            guard !comparators.isEmpty else { return true }
            switch mode {
            case .and:
                return comparators.allSatisfy { $0(entity) }
            case .or:
                return comparators.contains { $0(entity) }
            }
        }
        if let firstSort = sortedBy.first {
            let ascending = firstSort.order == .ascending
            filtered.sort { lhs, rhs in
                switch firstSort.by {
                case \VoxtSummaryEntity.$createdAt:
                    return ascending ? lhs.createdAt < rhs.createdAt : lhs.createdAt > rhs.createdAt
                case \VoxtSummaryEntity.$updatedAt:
                    return ascending ? lhs.updatedAt < rhs.updatedAt : lhs.updatedAt > rhs.updatedAt
                case \VoxtSummaryEntity.$seconds:
                    return ascending ? lhs.seconds < rhs.seconds : lhs.seconds > rhs.seconds
                case \VoxtSummaryEntity.$sourceCount:
                    return ascending ? lhs.sourceCount < rhs.sourceCount : lhs.sourceCount > rhs.sourceCount
                case \VoxtSummaryEntity.$title:
                    let cmp = lhs.title.localizedCaseInsensitiveCompare(rhs.title)
                    return ascending ? cmp == .orderedAscending : cmp == .orderedDescending
                default:
                    return ascending ? lhs.updatedAt < rhs.updatedAt : lhs.updatedAt > rhs.updatedAt
                }
            }
        }
        if let limit {
            return Array(filtered.prefix(max(0, limit)))
        }
        return filtered
    }

    func suggestedEntities() async throws -> [VoxtSummaryEntity] {
        await MainActor.run {
            VoxtSystemIntentBridge.shared.recentSummaries(limit: 10).map(VoxtSummaryEntity.init(snapshot:))
        }
    }
}

@available(iOS 18.0, *)
struct VoxtRecordingEntity: IndexedEntity, Transferable, URLRepresentableEntity {
    static var typeDisplayRepresentation: TypeDisplayRepresentation = "Voxt Recording"
    static var defaultQuery = VoxtRecordingEntityQuery()
    static var urlRepresentation: URLRepresentation {
        "voxt://recording/\(\.$identifier)"
    }

    var id: UUID

    @Property(title: "ID")
    var identifier: String

    @Property(title: "Title")
    var title: String

    @Property(title: "Transcript")
    var text: String

    @Property(title: "Raw Speech")
    var rawSpeech: String

    @Property(title: "Date")
    var date: Date

    @Property(title: "Duration (s)")
    var seconds: Double

    @Property(title: "Mode")
    var feature: String

    @Property(title: "Summary Count")
    var summaryCount: Int

    static var transferRepresentation: some TransferRepresentation {
        ProxyRepresentation(exporting: \.text)
    }

    init(snapshot: VoxtSystemIntentBridge.RecordingSnapshot) {
        self.id = snapshot.id
        self.identifier = snapshot.id.uuidString
        self.title = snapshot.title
        self.text = snapshot.text
        self.rawSpeech = snapshot.rawSpeech
        self.date = snapshot.date
        self.seconds = snapshot.seconds
        self.feature = snapshot.feature
        self.summaryCount = snapshot.summaryCount
    }

    var displayRepresentation: DisplayRepresentation {
        let displayTitle = title.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            ? String(text.prefix(60))
            : title
        let subtitle = text.trimmingCharacters(in: .whitespacesAndNewlines)
        return DisplayRepresentation(
            title: "\(displayTitle)",
            subtitle: subtitle.isEmpty ? nil : "\(String(subtitle.prefix(120)))"
        )
    }

    var attributeSet: CSSearchableItemAttributeSet {
        let attributes = CSSearchableItemAttributeSet(contentType: .audio)
        attributes.title = title.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            ? String(text.prefix(60))
            : title
        attributes.contentDescription = text
        attributes.textContent = text
        attributes.contentModificationDate = date
        attributes.duration = NSNumber(value: seconds)
        return attributes
    }
}

@available(iOS 18.0, *)
struct VoxtRecordingEntityQuery: EntityPropertyQuery, EntityStringQuery {
    typealias ComparatorMappingType = @Sendable (VoxtRecordingEntity) -> Bool

    static let properties = QueryProperties {
        Property(\VoxtRecordingEntity.$title) {
            ContainsComparator { needle in { $0.title.localizedCaseInsensitiveContains(needle) } }
            EqualToComparator { value in { $0.title.caseInsensitiveCompare(value) == .orderedSame } }
        }
        Property(\VoxtRecordingEntity.$text) {
            ContainsComparator { needle in { $0.text.localizedCaseInsensitiveContains(needle) } }
        }
        Property(\VoxtRecordingEntity.$feature) {
            EqualToComparator { value in { $0.feature.caseInsensitiveCompare(value) == .orderedSame } }
        }
        Property(\VoxtRecordingEntity.$date) {
            GreaterThanComparator { date in { $0.date > date } }
            GreaterThanOrEqualToComparator { date in { $0.date >= date } }
            LessThanComparator { date in { $0.date < date } }
            LessThanOrEqualToComparator { date in { $0.date <= date } }
        }
        Property(\VoxtRecordingEntity.$seconds) {
            GreaterThanComparator { value in { $0.seconds > value } }
            LessThanComparator { value in { $0.seconds < value } }
        }
        Property(\VoxtRecordingEntity.$summaryCount) {
            EqualToComparator { value in { $0.summaryCount == value } }
            GreaterThanOrEqualToComparator { value in { $0.summaryCount >= value } }
            LessThanOrEqualToComparator { value in { $0.summaryCount <= value } }
        }
    }

    static let sortingOptions = SortingOptions {
        SortableBy(\VoxtRecordingEntity.$date)
        SortableBy(\VoxtRecordingEntity.$seconds)
        SortableBy(\VoxtRecordingEntity.$summaryCount)
        SortableBy(\VoxtRecordingEntity.$title)
    }

    func entities(for identifiers: [UUID]) async throws -> [VoxtRecordingEntity] {
        await MainActor.run {
            VoxtSystemIntentBridge.shared.recordings(ids: identifiers).map(VoxtRecordingEntity.init(snapshot:))
        }
    }

    func entities(matching string: String) async throws -> [VoxtRecordingEntity] {
        await MainActor.run {
            VoxtSystemIntentBridge.shared.searchRecordings(query: string, limit: 25).map(VoxtRecordingEntity.init(snapshot:))
        }
    }

    func entities(
        matching comparators: [ComparatorMappingType],
        mode: ComparatorMode,
        sortedBy: [EntityQuerySort<VoxtRecordingEntity>],
        limit: Int?
    ) async throws -> [VoxtRecordingEntity] {
        let all = await MainActor.run {
            VoxtSystemIntentBridge.shared.allRecordings(limit: 500).map(VoxtRecordingEntity.init(snapshot:))
        }
        var filtered = all.filter { entity in
            guard !comparators.isEmpty else { return true }
            switch mode {
            case .and:
                return comparators.allSatisfy { $0(entity) }
            case .or:
                return comparators.contains { $0(entity) }
            }
        }
        if let firstSort = sortedBy.first {
            let ascending = firstSort.order == .ascending
            filtered.sort { lhs, rhs in
                switch firstSort.by {
                case \VoxtRecordingEntity.$date:
                    return ascending ? lhs.date < rhs.date : lhs.date > rhs.date
                case \VoxtRecordingEntity.$seconds:
                    return ascending ? lhs.seconds < rhs.seconds : lhs.seconds > rhs.seconds
                case \VoxtRecordingEntity.$summaryCount:
                    return ascending ? lhs.summaryCount < rhs.summaryCount : lhs.summaryCount > rhs.summaryCount
                case \VoxtRecordingEntity.$title:
                    let cmp = lhs.title.localizedCaseInsensitiveCompare(rhs.title)
                    return ascending ? cmp == .orderedAscending : cmp == .orderedDescending
                default:
                    return ascending ? lhs.date < rhs.date : lhs.date > rhs.date
                }
            }
        }
        if let limit {
            return Array(filtered.prefix(max(0, limit)))
        }
        return filtered
    }

    func suggestedEntities() async throws -> [VoxtRecordingEntity] {
        await MainActor.run {
            VoxtSystemIntentBridge.shared.recentRecordings(limit: 10).map(VoxtRecordingEntity.init(snapshot:))
        }
    }
}

@available(iOS 18.0, *)
struct VoxtConnectorEntity: AppEntity {
    static var typeDisplayRepresentation: TypeDisplayRepresentation = "Voxt Connected App"
    static var defaultQuery = VoxtConnectorEntityQuery()

    var id: String

    @Property(title: "Name")
    var name: String

    @Property(title: "Kind")
    var kind: String

    @Property(title: "Default Tool")
    var defaultTool: String

    @Property(title: "Auto-Save Enabled")
    var autoSaveEnabled: Bool

    init(snapshot: VoxtSystemIntentBridge.ConnectorSnapshot) {
        self.id = snapshot.id
        self.name = snapshot.name
        self.kind = snapshot.kind
        self.defaultTool = snapshot.defaultTool
        self.autoSaveEnabled = snapshot.autoSaveEnabled
    }

    var displayRepresentation: DisplayRepresentation {
        DisplayRepresentation(
            title: "\(name)",
            subtitle: defaultTool.isEmpty ? nil : "\(defaultTool)"
        )
    }
}

@available(iOS 18.0, *)
struct VoxtConnectorEntityQuery: EntityStringQuery {
    func entities(for identifiers: [String]) async throws -> [VoxtConnectorEntity] {
        await MainActor.run {
            VoxtSystemIntentBridge.shared.connectors(ids: identifiers).map(VoxtConnectorEntity.init(snapshot:))
        }
    }

    func entities(matching string: String) async throws -> [VoxtConnectorEntity] {
        await MainActor.run {
            VoxtSystemIntentBridge.shared.connectedConnectors(query: string).map(VoxtConnectorEntity.init(snapshot:))
        }
    }

    func suggestedEntities() async throws -> [VoxtConnectorEntity] {
        await MainActor.run {
            VoxtSystemIntentBridge.shared.connectedConnectors().map(VoxtConnectorEntity.init(snapshot:))
        }
    }
}

// MARK: - Composable AppEnums

@available(iOS 18.0, *)
enum VoiceMemoryWindow: String, AppEnum {
    case today
    case last24Hours
    case last3Days
    case last7Days
    case last30Days

    static var typeDisplayRepresentation: TypeDisplayRepresentation = "Time Range"
    static var caseDisplayRepresentations: [VoiceMemoryWindow: DisplayRepresentation] = [
        .today: "Today",
        .last24Hours: "Last 24 Hours",
        .last3Days: "Last 3 Days",
        .last7Days: "This Week",
        .last30Days: "This Month",
    ]

    var hours: Int {
        switch self {
        case .today: return 24
        case .last24Hours: return 24
        case .last3Days: return 72
        case .last7Days: return 168
        case .last30Days: return 720
        }
    }

    var startDate: Date {
        let now = Date()
        if self == .today {
            return Calendar.current.startOfDay(for: now)
        }
        return now.addingTimeInterval(-Double(hours) * 3600)
    }
}

@available(iOS 18.0, *)
enum VoxtCaptureMode: String, AppEnum {
    case transcribe
    case translate
    case rewrite

    static var typeDisplayRepresentation: TypeDisplayRepresentation = "Capture Mode"
    static var caseDisplayRepresentations: [VoxtCaptureMode: DisplayRepresentation] = [
        .transcribe: "Transcribe",
        .translate: "Translate",
        .rewrite: "Rewrite",
    ]

    var feature: Feature {
        switch self {
        case .transcribe: return .transcribe
        case .translate: return .translate
        case .rewrite: return .rewrite
        }
    }
}

@available(iOS 18.0, *)
enum VoxtRecordingStatus: String, AppEnum {
    case idle
    case starting
    case recording
    case paused
    case recognizing
    case composing
    case done
    case failed

    static var typeDisplayRepresentation: TypeDisplayRepresentation = "Recording Status"
    static var caseDisplayRepresentations: [VoxtRecordingStatus: DisplayRepresentation] = [
        .idle: "Idle",
        .starting: "Starting",
        .recording: "Recording",
        .paused: "Paused",
        .recognizing: "Transcribing",
        .composing: "Processing",
        .done: "Done",
        .failed: "Failed",
    ]

    init(snapshot: VoxtSystemIntentBridge.RecordingStatusSnapshot) {
        self = VoxtRecordingStatus(rawValue: snapshot.rawValue) ?? .idle
    }

    var localizedLabel: String {
        switch self {
        case .idle: return NSLocalizedString("Idle", comment: "")
        case .starting: return NSLocalizedString("Starting", comment: "")
        case .recording: return NSLocalizedString("Recording", comment: "")
        case .paused: return NSLocalizedString("Paused", comment: "")
        case .recognizing: return NSLocalizedString("Transcribing", comment: "")
        case .composing: return NSLocalizedString("Processing", comment: "")
        case .done: return NSLocalizedString("Done", comment: "")
        case .failed: return NSLocalizedString("Failed", comment: "")
        }
    }
}

@available(iOS 18.0, *)
enum VoxtTextProcessMode: String, AppEnum {
    case clean
    case translate
    case rewrite
    case custom

    static var typeDisplayRepresentation: TypeDisplayRepresentation = "Process Mode"
    static var caseDisplayRepresentations: [VoxtTextProcessMode: DisplayRepresentation] = [
        .clean: "Clean Up",
        .translate: "Translate",
        .rewrite: "Rewrite",
        .custom: "Custom Instruction",
    ]

    var bridgeMode: VoxtSystemIntentBridge.TextProcessMode {
        VoxtSystemIntentBridge.TextProcessMode(rawValue: rawValue) ?? .clean
    }
}

@available(iOS 18.0, *)
enum VoxtConnectorScope: String, AppEnum {
    case summaryOnly
    case summaryAndTranscript
    case transcriptOnly

    static var typeDisplayRepresentation: TypeDisplayRepresentation = "Content Scope"
    static var caseDisplayRepresentations: [VoxtConnectorScope: DisplayRepresentation] = [
        .summaryOnly: "Summary Only",
        .summaryAndTranscript: "Summary and Transcript",
        .transcriptOnly: "Transcript Only",
    ]

    var mcpScope: KotoMCPContentScope {
        switch self {
        case .summaryOnly: return .summaryOnly
        case .summaryAndTranscript: return .summaryAndTranscript
        case .transcriptOnly: return .transcriptOnly
        }
    }
}

// MARK: - Layer 1: Capture Transport

/// Toggles background Voxt recording on a single hardware trigger (Action Button, Back Tap, NFC).
/// Lives exclusively in the Main App target so no extension exports a duplicate discoverable intent.
@available(iOS 18.0, *)
struct ToggleVoxtRecordingIntent: AudioRecordingIntent, LiveActivityIntent {
    static var title: LocalizedStringResource = "Toggle Voxt Recording"
    static var description = IntentDescription("Starts recording with Voxt if idle, or stops and transcribes if already recording.")
    static var openAppWhenRun: Bool = false
    @available(iOS 26.0, *)
    static var supportedModes: IntentModes { [.background, .foreground(.dynamic)] }
    static var authenticationPolicy: IntentAuthenticationPolicy = .alwaysAllowed

    func perform() async throws -> some IntentResult & ReturnsValue<Bool> {
        let first = try await VoxtSystemIntentBridge.shared.toggleRecordingForAudioIntent(
            isInForeground: !VoxtProcessLifecycle.shared.isBackground
        )
        switch first.outcome {
        case .started:
            return .result(value: first.isRecording)
        case .scheduledAfterForegroundReturn:
            return .result(value: false)
        case .needsForeground:
            if #available(iOS 26.0, *) {
                try await continueInForeground(alwaysConfirm: false)
                let retry = try await VoxtSystemIntentBridge.shared.toggleRecordingForAudioIntent(isInForeground: true)
                switch retry.outcome {
                case .started:
                    return .result(value: retry.isRecording)
                case .scheduledAfterForegroundReturn, .needsForeground:
                    return .result(value: false)
                }
            }
            throw VoxtSystemIntentBridge.BridgeError.recordingFailed(
                NSLocalizedString("Open Voxt and enable Live Activities to record from Siri.", comment: "")
            )
        }
    }
}

@available(iOS 18.0, *)
struct StartVoxtRecordingWithModeIntent: AudioRecordingIntent, LiveActivityIntent {
    static var title: LocalizedStringResource = "Start Voxt Recording with Mode"
    static var description = IntentDescription("Starts a background Voxt recording in Transcribe, Translate, or Rewrite mode.")
    static var openAppWhenRun: Bool = false
    @available(iOS 26.0, *)
    static var supportedModes: IntentModes { [.background, .foreground(.dynamic)] }
    static var authenticationPolicy: IntentAuthenticationPolicy = .alwaysAllowed

    @Parameter(title: "Mode", default: .transcribe)
    var mode: VoxtCaptureMode

    func perform() async throws -> some IntentResult & ReturnsValue<Bool> {
        let outcome = try await VoxtSystemIntentBridge.shared.startRecordingForAudioIntent(
            feature: mode.feature,
            isInForeground: !VoxtProcessLifecycle.shared.isBackground
        )
        switch outcome {
        case .started:
            return .result(value: true)
        case .scheduledAfterForegroundReturn:
            return .result(value: false)
        case .needsForeground:
            if #available(iOS 26.0, *) {
                try await continueInForeground(alwaysConfirm: false)
                let retry = try await VoxtSystemIntentBridge.shared.startRecordingForAudioIntent(
                    feature: mode.feature,
                    isInForeground: true
                )
                switch retry {
                case .started:
                    return .result(value: true)
                case .scheduledAfterForegroundReturn, .needsForeground:
                    return .result(value: false)
                }
            }
            throw VoxtSystemIntentBridge.BridgeError.recordingFailed(
                NSLocalizedString("Open Voxt and enable Live Activities to record from Siri.", comment: "")
            )
        }
    }
}

@available(iOS 18.0, *)
struct PauseResumeVoxtRecordingIntent: AppIntent, AudioRecordingIntent, LiveActivityIntent {
    static var title: LocalizedStringResource = "Pause or Resume Voxt Recording"
    static var description = IntentDescription("Pauses an active Voxt recording, or resumes it if paused.")
    static var openAppWhenRun: Bool = false
    @available(iOS 26.0, *)
    static var supportedModes: IntentModes { [.background, .foreground(.dynamic)] }
    static var authenticationPolicy: IntentAuthenticationPolicy = .alwaysAllowed

    func perform() async throws -> some IntentResult & ReturnsValue<VoxtRecordingStatus> {
        let snapshot = try await VoxtSystemIntentBridge.shared.pauseOrResumeRecording()
        let status = VoxtRecordingStatus(snapshot: snapshot)
        return .result(value: status)
    }
}

@available(iOS 18.0, *)
struct StopVoxtRecordingIntent: AppIntent {
    static var title: LocalizedStringResource = "Stop Voxt Recording"
    static var description = IntentDescription("Stops the active Voxt recording and transcribes it, optionally waiting to return the finished recording.")
    static var openAppWhenRun: Bool = false

    @Parameter(title: "Wait for Transcript", default: false)
    var waitForTranscript: Bool

    func perform() async throws -> some IntentResult & ReturnsValue<VoxtRecordingEntity?> & ProvidesDialog {
        if waitForTranscript {
            let snapshot = try await VoxtSystemIntentBridge.shared.stopRecordingAndAwaitTranscript()
            guard let snapshot else {
                return .result(value: nil, dialog: "Voxt is not currently recording.")
            }
            let entity = VoxtRecordingEntity(snapshot: snapshot)
            return .result(value: entity, dialog: "\(String(snapshot.text.prefix(180)))")
        }
        let stopped = await MainActor.run {
            VoxtSystemIntentBridge.shared.stopRecording()
        }
        return .result(value: nil, dialog: stopped ? "Stopped recording and started transcribing." : "Voxt is not currently recording.")
    }
}

@available(iOS 18.0, *)
struct CancelVoxtRecordingIntent: AppIntent {
    static var title: LocalizedStringResource = "Cancel Voxt Recording"
    static var description = IntentDescription("Cancels the active Voxt recording without saving.")
    static var openAppWhenRun: Bool = false

    func perform() async throws -> some IntentResult & ReturnsValue<Bool> & ProvidesDialog {
        let cancelled = await MainActor.run {
            VoxtSystemIntentBridge.shared.cancelRecording()
        }
        return .result(value: cancelled, dialog: cancelled ? "Cancelled Voxt recording." : "Voxt is not currently recording.")
    }
}

@available(iOS 18.0, *)
struct GetVoxtRecordingStatusIntent: AppIntent {
    static var title: LocalizedStringResource = "Get Voxt Recording Status"
    static var description = IntentDescription("Returns the current Voxt capture state for branching automations.")
    static var openAppWhenRun: Bool = false

    func perform() async throws -> some IntentResult & ReturnsValue<VoxtRecordingStatus> {
        let snapshot = await MainActor.run {
            VoxtSystemIntentBridge.shared.recordingStatus()
        }
        return .result(value: VoxtRecordingStatus(snapshot: snapshot))
    }
}

// MARK: - Layer 2: Query & N:M Graph Traversal

@available(iOS 18.0, *)
struct GetLatestTranscriptIntent: AppIntent {
    static var title: LocalizedStringResource = "Get Latest Voxt Transcript"
    static var description = IntentDescription("Returns the text of your most recent Voxt recording.")
    static var openAppWhenRun: Bool = false

    func perform() async throws -> some IntentResult & ReturnsValue<String> & ProvidesDialog {
        let snapshot = await MainActor.run {
            VoxtSystemIntentBridge.shared.latestTranscript()
        }
        guard let snapshot else {
            return .result(value: "", dialog: "You do not have any Voxt recordings yet.")
        }
        let text = snapshot.text
        return .result(value: text, dialog: "\(String(text.prefix(180)))")
    }
}

@available(iOS 18.0, *)
struct GetLatestSummaryIntent: AppIntent {
    static var title: LocalizedStringResource = "Get Latest Voxt Summary"
    static var description = IntentDescription("Returns the most recent summary generated by Voxt.")
    static var openAppWhenRun: Bool = false

    func perform() async throws -> some IntentResult & ReturnsValue<VoxtSummaryEntity> & ProvidesDialog {
        let snapshot = await MainActor.run {
            VoxtSystemIntentBridge.shared.latestSummary()
        }
        guard let snapshot else {
            throw VoxtSystemIntentBridge.BridgeError.noSummaries
        }
        let entity = VoxtSummaryEntity(snapshot: snapshot)
        return .result(value: entity, dialog: "\(snapshot.title)")
    }
}

@available(iOS 18.0, *)
struct SearchVoxtSummariesIntent: AppIntent {
    static var title: LocalizedStringResource = "Search Voxt Summaries"
    static var description = IntentDescription("Searches your saved Voxt summaries by keyword.")
    static var openAppWhenRun: Bool = false

    @Parameter(title: "Query")
    var query: String

    func perform() async throws -> some IntentResult & ReturnsValue<[VoxtSummaryEntity]> {
        let entities = await MainActor.run {
            VoxtSystemIntentBridge.shared.searchSummaries(query: query, limit: 15).map(VoxtSummaryEntity.init(snapshot:))
        }
        return .result(value: entities)
    }
}

@available(iOS 18.0, *)
struct SearchVoxtRecordingsIntent: AppIntent {
    static var title: LocalizedStringResource = "Search Voxt Recordings"
    static var description = IntentDescription("Searches your saved Voxt transcripts and recordings by keyword.")
    static var openAppWhenRun: Bool = false

    @Parameter(title: "Query")
    var query: String

    func perform() async throws -> some IntentResult & ReturnsValue<[VoxtRecordingEntity]> {
        let entities = await MainActor.run {
            VoxtSystemIntentBridge.shared.searchRecordings(query: query, limit: 15).map(VoxtRecordingEntity.init(snapshot:))
        }
        return .result(value: entities)
    }
}

@available(iOS 18.0, *)
struct FindVoxtRecordingsIntent: AppIntent {
    static var title: LocalizedStringResource = "Find Voxt Recordings"
    static var description = IntentDescription("Finds Voxt recordings filtered by optional time range, custom dates, or keyword.")
    static var openAppWhenRun: Bool = false

    @Parameter(title: "Time Range")
    var window: VoiceMemoryWindow?

    @Parameter(title: "Start Date")
    var startDate: Date?

    @Parameter(title: "End Date")
    var endDate: Date?

    @Parameter(title: "Query")
    var query: String?

    @Parameter(title: "Limit", default: 20)
    var limit: Int

    func perform() async throws -> some IntentResult & ReturnsValue<[VoxtRecordingEntity]> {
        let lower = startDate ?? window?.startDate
        let upper = endDate ?? (window != nil ? Date() : nil)
        let entities = await MainActor.run {
            VoxtSystemIntentBridge.shared.findRecordings(
                query: query,
                since: lower,
                until: upper,
                limit: limit
            ).map(VoxtRecordingEntity.init(snapshot:))
        }
        return .result(value: entities)
    }
}

@available(iOS 18.0, *)
struct FindVoxtSummariesIntent: AppIntent {
    static var title: LocalizedStringResource = "Find Voxt Summaries"
    static var description = IntentDescription("Finds Voxt summaries filtered by optional time range, custom dates, or keyword.")
    static var openAppWhenRun: Bool = false

    @Parameter(title: "Time Range")
    var window: VoiceMemoryWindow?

    @Parameter(title: "Start Date")
    var startDate: Date?

    @Parameter(title: "End Date")
    var endDate: Date?

    @Parameter(title: "Query")
    var query: String?

    @Parameter(title: "Limit", default: 20)
    var limit: Int

    func perform() async throws -> some IntentResult & ReturnsValue<[VoxtSummaryEntity]> {
        let lower = startDate ?? window?.startDate
        let upper = endDate ?? (window != nil ? Date() : nil)
        let entities = await MainActor.run {
            VoxtSystemIntentBridge.shared.findSummaries(
                query: query,
                since: lower,
                until: upper,
                limit: limit
            ).map(VoxtSummaryEntity.init(snapshot:))
        }
        return .result(value: entities)
    }
}

@available(iOS 18.0, *)
struct GetVoxtSummarySourcesIntent: AppIntent {
    static var title: LocalizedStringResource = "Get Voxt Summary Sources"
    static var description = IntentDescription("Returns all surviving source recordings linked to a Voxt summary.")
    static var openAppWhenRun: Bool = false

    @Parameter(title: "Summary")
    var summary: VoxtSummaryEntity

    func perform() async throws -> some IntentResult & ReturnsValue<[VoxtRecordingEntity]> {
        let entities = try await MainActor.run {
            try VoxtSystemIntentBridge.shared.recordingsForSummary(id: summary.id).map(VoxtRecordingEntity.init(snapshot:))
        }
        return .result(value: entities)
    }
}

@available(iOS 18.0, *)
struct GetVoxtRecordingSummariesIntent: AppIntent {
    static var title: LocalizedStringResource = "Get Voxt Recording Summaries"
    static var description = IntentDescription("Returns all standalone summaries linked to a Voxt recording.")
    static var openAppWhenRun: Bool = false

    @Parameter(title: "Recording")
    var recording: VoxtRecordingEntity

    func perform() async throws -> some IntentResult & ReturnsValue<[VoxtSummaryEntity]> {
        let entities = await MainActor.run {
            VoxtSystemIntentBridge.shared.summariesForRecording(id: recording.id).map(VoxtSummaryEntity.init(snapshot:))
        }
        return .result(value: entities)
    }
}

// MARK: - Layer 3: N:M Synthesis

@available(iOS 18.0, *)
struct SummarizeLatestRecordingIntent: AppIntent {
    static var title: LocalizedStringResource = "Summarize Latest Voxt Recording"
    static var description = IntentDescription("Generates a structured summary, takeaways, and action items for your newest Voxt recording.")
    static var openAppWhenRun: Bool = false

    func perform() async throws -> some IntentResult & ReturnsValue<VoxtSummaryEntity> & ProvidesDialog {
        let snapshot = try await VoxtSystemIntentBridge.shared.summarizeLatestRecording()
        let entity = VoxtSummaryEntity(snapshot: snapshot)
        return .result(value: entity, dialog: "Created summary: \(snapshot.title)")
    }
}

@available(iOS 18.0, *)
struct SummarizeVoxtRecordingsIntent: AppIntent {
    static var title: LocalizedStringResource = "Summarize Voxt Recordings"
    static var description = IntentDescription("Synthesizes one or more Voxt recordings into a single structured summary with an optional custom instruction.")
    static var openAppWhenRun: Bool = false

    @Parameter(title: "Recordings")
    var recordings: [VoxtRecordingEntity]

    @Parameter(title: "Instruction")
    var instruction: String?

    func perform() async throws -> some IntentResult & ReturnsValue<VoxtSummaryEntity> & ProvidesDialog {
        let snapshot = try await VoxtSystemIntentBridge.shared.summarizeRecordings(
            ids: recordings.map(\.id),
            instruction: instruction
        )
        let entity = VoxtSummaryEntity(snapshot: snapshot)
        return .result(value: entity, dialog: "Created summary: \(snapshot.title)")
    }
}

@available(iOS 18.0, *)
struct CombineVoxtSummariesIntent: AppIntent {
    static var title: LocalizedStringResource = "Combine Voxt Summaries"
    static var description = IntentDescription("Combines one or more Voxt summaries into a higher-level summary (such as daily to weekly rollups).")
    static var openAppWhenRun: Bool = false

    @Parameter(title: "Summaries")
    var summaries: [VoxtSummaryEntity]

    @Parameter(title: "Instruction")
    var instruction: String?

    func perform() async throws -> some IntentResult & ReturnsValue<VoxtSummaryEntity> & ProvidesDialog {
        let snapshot = try await VoxtSystemIntentBridge.shared.combineSummaries(
            ids: summaries.map(\.id),
            instruction: instruction
        )
        let entity = VoxtSummaryEntity(snapshot: snapshot)
        return .result(value: entity, dialog: "Created combined summary: \(snapshot.title)")
    }
}

@available(iOS 18.0, *)
struct SummarizeTodayRecordingsIntent: AppIntent {
    static var title: LocalizedStringResource = "Summarize Today's Voxt Recordings"
    static var description = IntentDescription("Merges all Voxt recordings captured today into one structured digest with takeaways and action items.")
    static var openAppWhenRun: Bool = false

    func perform() async throws -> some IntentResult & ReturnsValue<VoxtSummaryEntity> & ProvidesDialog {
        let snapshot = try await VoxtSystemIntentBridge.shared.summarizeTodayRecordings()
        let entity = VoxtSummaryEntity(snapshot: snapshot)
        return .result(value: entity, dialog: "Created today's digest: \(snapshot.title)")
    }
}

// MARK: - Layer 4: Arbitrary-Context Voice Memory Q&A

@available(iOS 18.0, *)
struct AskVoxtSummaryIntent: AppIntent {
    static var title: LocalizedStringResource = "Ask Voxt Summary"
    static var description = IntentDescription("Asks a follow-up question grounded in a Voxt summary and its source recordings.")
    static var openAppWhenRun: Bool = false

    @Parameter(title: "Summary")
    var summary: VoxtSummaryEntity?

    @Parameter(title: "Question")
    var question: String

    func perform() async throws -> some IntentResult & ReturnsValue<String> & ProvidesDialog {
        let answer = try await VoxtSystemIntentBridge.shared.askSummary(id: summary?.id, question: question)
        return .result(value: answer, dialog: "\(String(answer.prefix(200)))")
    }
}

@available(iOS 18.0, *)
struct AskRecentVoiceMemoryIntent: AppIntent {
    static var title: LocalizedStringResource = "Ask Recent Voxt Voice Memory"
    static var description = IntentDescription("Asks a question grounded in your Voxt recordings and summaries within the chosen time range.")
    static var openAppWhenRun: Bool = false

    @Parameter(title: "Time Range", default: .last24Hours)
    var window: VoiceMemoryWindow

    @Parameter(title: "Start Date")
    var startDate: Date?

    @Parameter(title: "End Date")
    var endDate: Date?

    @Parameter(title: "Question", requestValueDialog: "What would you like to ask?")
    var question: String

    func perform() async throws -> some IntentResult & ReturnsValue<String> & ProvidesDialog {
        let now = Date()
        let lower = startDate ?? window.startDate
        let upper = endDate ?? now
        let answer = try await VoxtSystemIntentBridge.shared.askRecentMemory(since: lower, until: upper, question: question)
        return .result(value: answer, dialog: "\(String(answer.prefix(200)))")
    }
}

@available(iOS 18.0, *)
struct AskVoxtContextIntent: AppIntent {
    static var title: LocalizedStringResource = "Ask Voxt Context"
    static var description = IntentDescription("Asks a question grounded across any combination of Voxt recordings, summaries, time ranges, or keywords.")
    static var openAppWhenRun: Bool = false

    @Parameter(title: "Recordings")
    var recordings: [VoxtRecordingEntity]?

    @Parameter(title: "Summaries")
    var summaries: [VoxtSummaryEntity]?

    @Parameter(title: "Time Range")
    var window: VoiceMemoryWindow?

    @Parameter(title: "Start Date")
    var startDate: Date?

    @Parameter(title: "End Date")
    var endDate: Date?

    @Parameter(title: "Query")
    var query: String?

    @Parameter(title: "Question", requestValueDialog: "What would you like to ask?")
    var question: String

    func perform() async throws -> some IntentResult & ReturnsValue<String> & ProvidesDialog {
        let lower = startDate ?? window?.startDate
        let upper = endDate ?? (window != nil ? Date() : nil)
        let answer = try await VoxtSystemIntentBridge.shared.askContext(
            recordingIDs: recordings?.map(\.id) ?? [],
            summaryIDs: summaries?.map(\.id) ?? [],
            query: query,
            since: lower,
            until: upper,
            question: question
        )
        return .result(value: answer, dialog: "\(String(answer.prefix(200)))")
    }
}

// MARK: - Layer 5: Text Process Engine

@available(iOS 18.0, *)
struct ProcessTextWithVoxtIntent: AppIntent {
    static var title: LocalizedStringResource = "Process Text with Voxt"
    static var description = IntentDescription("Cleans up, translates, rewrites, or transforms any text using your Voxt dictionary and configured language model.")
    static var openAppWhenRun: Bool = false

    @Parameter(title: "Text")
    var text: String

    @Parameter(title: "Mode", default: .clean)
    var mode: VoxtTextProcessMode

    @Parameter(title: "Instruction")
    var instruction: String?

    @Parameter(title: "Target Language")
    var targetLanguage: String?

    func perform() async throws -> some IntentResult & ReturnsValue<String> & ProvidesDialog {
        let processed = try await VoxtSystemIntentBridge.shared.processText(
            text,
            mode: mode.bridgeMode,
            instruction: instruction,
            targetLanguage: targetLanguage
        )
        return .result(value: processed, dialog: "\(String(processed.prefix(180)))")
    }
}

// MARK: - Layer 6: Dynamic MCP Dispatch

@available(iOS 18.0, *)
struct SendSummaryToVoxtConnectorIntent: AppIntent {
    static var title: LocalizedStringResource = "Send Summary to Voxt Connector"
    static var description = IntentDescription("Sends any Voxt summary to any connected built-in or custom MCP app.")
    static var openAppWhenRun: Bool = false

    @Parameter(title: "Summary")
    var summary: VoxtSummaryEntity

    @Parameter(title: "Connected App")
    var connector: VoxtConnectorEntity

    @Parameter(title: "Content Scope")
    var scope: VoxtConnectorScope?

    func perform() async throws -> some IntentResult & ReturnsValue<String> & ProvidesDialog {
        let outcome = try await VoxtSystemIntentBridge.shared.sendSummaryToConnector(
            summaryID: summary.id,
            connectorID: connector.id,
            scope: scope?.mcpScope
        )
        return .result(value: outcome, dialog: "Sent \(summary.title) to \(connector.name).")
    }
}

@available(iOS 18.0, *)
struct SendRecordingToVoxtConnectorIntent: AppIntent {
    static var title: LocalizedStringResource = "Send Recording to Voxt Connector"
    static var description = IntentDescription("Sends any Voxt recording to any connected built-in or custom MCP app.")
    static var openAppWhenRun: Bool = false

    @Parameter(title: "Recording")
    var recording: VoxtRecordingEntity

    @Parameter(title: "Connected App")
    var connector: VoxtConnectorEntity

    @Parameter(title: "Content Scope")
    var scope: VoxtConnectorScope?

    func perform() async throws -> some IntentResult & ReturnsValue<String> & ProvidesDialog {
        let outcome = try await VoxtSystemIntentBridge.shared.sendRecordingToConnector(
            recordingID: recording.id,
            connectorID: connector.id,
            scope: scope?.mcpScope
        )
        return .result(value: outcome, dialog: "Sent recording to \(connector.name).")
    }
}

// MARK: - Direct Tap-to-Open Navigation (Siri, Spotlight & Shortcuts Entity Cards)

@available(iOS 18.0, *)
struct OpenVoxtSummaryIntent: OpenIntent {
    static var title: LocalizedStringResource = "Open Voxt Summary"
    static var description = IntentDescription("Opens a specific Voxt summary directly in the app.")
    static var openAppWhenRun: Bool = true

    @Parameter(title: "Summary")
    var target: VoxtSummaryEntity

    func perform() async throws -> some IntentResult {
        await MainActor.run {
            VoxtSystemIntentBridge.shared.openSummary(id: target.id)
        }
        return .result()
    }
}

@available(iOS 18.0, *)
struct OpenVoxtRecordingIntent: OpenIntent {
    static var title: LocalizedStringResource = "Open Voxt Recording"
    static var description = IntentDescription("Opens a specific Voxt recording and transcript directly in the app.")
    static var openAppWhenRun: Bool = true

    @Parameter(title: "Recording")
    var target: VoxtRecordingEntity

    func perform() async throws -> some IntentResult {
        await MainActor.run {
            VoxtSystemIntentBridge.shared.openRecording(id: target.id)
        }
        return .result()
    }
}

// MARK: - Curated Siri Voice Shortcuts (<= 10 per Apple AppShortcutsProvider limit)

@available(iOS 18.0, *)
struct VoxtAppShortcutsProvider: AppShortcutsProvider {
    static var appShortcuts: [AppShortcut] {
        AppShortcut(
            intent: StartVoxtRecordingIntent(),
            phrases: [
                "Start recording with \(.applicationName)",
                "Use \(.applicationName) to start recording",
                "Record a voice note in \(.applicationName)",
                "Record with \(.applicationName)"
            ],
            shortTitle: "Start Recording",
            systemImageName: "waveform.circle.fill"
        )
        AppShortcut(
            intent: ToggleVoxtRecordingIntent(),
            phrases: [
                "Toggle recording in \(.applicationName)"
            ],
            shortTitle: "Toggle Recording",
            systemImageName: "record.circle"
        )
        AppShortcut(
            intent: StopVoxtRecordingIntent(),
            phrases: [
                "Stop recording in \(.applicationName)"
            ],
            shortTitle: "Stop Recording",
            systemImageName: "stop.circle.fill"
        )
        AppShortcut(
            intent: SummarizeTodayRecordingsIntent(),
            phrases: [
                "Summarize today's recordings in \(.applicationName)"
            ],
            shortTitle: "Today's Digest",
            systemImageName: "text.badge.plus"
        )
        AppShortcut(
            intent: AskRecentVoiceMemoryIntent(),
            phrases: [
                "Ask \(.applicationName) about \(\.$window)",
                "Ask my recent voice memory in \(.applicationName)"
            ],
            shortTitle: "Ask Recent Memory",
            systemImageName: "bubble.left.and.text.bubble.right"
        )
        AppShortcut(
            intent: GetLatestTranscriptIntent(),
            phrases: [
                "Get my latest transcript from \(.applicationName)"
            ],
            shortTitle: "Latest Transcript",
            systemImageName: "doc.text"
        )
        AppShortcut(
            intent: GetLatestSummaryIntent(),
            phrases: [
                "Get my latest summary from \(.applicationName)"
            ],
            shortTitle: "Latest Summary",
            systemImageName: "text.alignleft"
        )
        AppShortcut(
            intent: SummarizeLatestRecordingIntent(),
            phrases: [
                "Summarize my latest recording in \(.applicationName)"
            ],
            shortTitle: "Summarize Latest",
            systemImageName: "sparkles"
        )
        AppShortcut(
            intent: AskVoxtSummaryIntent(),
            phrases: [
                "Ask a question about my summary in \(.applicationName)"
            ],
            shortTitle: "Ask Summary",
            systemImageName: "quote.bubble"
        )
        AppShortcut(
            intent: SendRecordingToVoxtConnectorIntent(),
            phrases: [
                "Send my latest note with \(.applicationName)"
            ],
            shortTitle: "Send Latest Note",
            systemImageName: "paperplane.fill"
        )
    }
}

@available(iOS 18.0, *)
enum VoxtSpotlightIndexer {
    static func refreshAll() async {
        let (summaries, recordings) = await MainActor.run {
            let bridge = VoxtSystemIntentBridge.shared
            return (
                bridge.recentSummaries(limit: 50).map(VoxtSummaryEntity.init(snapshot:)),
                bridge.recentRecordings(limit: 50).map(VoxtRecordingEntity.init(snapshot:))
            )
        }
        let index = CSSearchableIndex.default()
        if !summaries.isEmpty {
            try? await index.indexAppEntities(summaries)
        }
        if !recordings.isEmpty {
            try? await index.indexAppEntities(recordings)
        }
    }
}
