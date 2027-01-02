import Foundation
import KotoSessionKit

// The Go core's JSON types (ios/voxtcore/api.go): field names match its
// JSON tags.

/// The language model a request goes to: a preset with the user's
/// overrides and the key read from the Keychain.
public struct CoreProvider: Codable, Equatable, Sendable {
    public var preset: String
    public var baseURL: String?
    public var model: String?
    public var key: String?

    public init(preset: String, baseURL: String? = nil, model: String? = nil, key: String? = nil) {
        self.preset = preset
        self.baseURL = baseURL
        self.model = model
        self.key = key
    }
}

/// A dictionary entry: the term as it must be written and what speech
/// recognition tends to make of it.
public struct Term: Codable, Equatable, Hashable, Identifiable, Sendable {
    public var id = UUID()
    public var term: String
    public var aliases: [String]

    public init(term: String, aliases: [String] = []) {
        self.term = term
        self.aliases = aliases
    }

    enum CodingKeys: String, CodingKey { case term, aliases }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        term = try c.decode(String.self, forKey: .term)
        aliases = try c.decodeIfPresent([String].self, forKey: .aliases) ?? []
    }

    public static func == (lhs: Term, rhs: Term) -> Bool {
        lhs.term == rhs.term && lhs.aliases == rhs.aliases
    }

    public func hash(into hasher: inout Hasher) {
        hasher.combine(term)
        hasher.combine(aliases)
    }
}

/// A spoken trigger and the text it stands for.
public struct Snippet: Codable, Equatable, Hashable, Identifiable, Sendable {
    public var id = UUID()
    public var trigger: String
    public var text: String

    public init(trigger: String, text: String) {
        self.trigger = trigger
        self.text = text
    }

    enum CodingKeys: String, CodingKey { case trigger, text }

    public static func == (lhs: Snippet, rhs: Snippet) -> Bool {
        lhs.trigger == rhs.trigger && lhs.text == rhs.text
    }

    public func hash(into hasher: inout Hasher) {
        hasher.combine(trigger)
        hasher.combine(text)
    }
}

/// A feature's settings, as the core reads them.
public struct CoreFeature: Codable, Equatable, Sendable {
    public var cleanup: Bool
    public var basicCleanup: Bool?
    public var structure: Bool?
    public var prompt: String?
    public var systemOverride: String?
    public var omitTrailingPeriod: Bool?
    public var chineseSpacing: String?

    public init(
        cleanup: Bool,
        basicCleanup: Bool? = nil,
        structure: Bool? = nil,
        prompt: String? = nil,
        systemOverride: String? = nil,
        omitTrailingPeriod: Bool? = nil,
        chineseSpacing: String? = nil
    ) {
        self.cleanup = cleanup
        self.basicCleanup = basicCleanup
        self.structure = structure
        self.prompt = prompt
        self.systemOverride = systemOverride
        self.omitTrailingPeriod = omitTrailingPeriod
        self.chineseSpacing = chineseSpacing
    }
}

/// Request to render the exact shared Go `internal/compose` system prompts for the
/// current settings (used both to keep the lightweight keyboard extension 100% synced
/// with desktop prompts and to let Developer Options inspect/override built-in templates).
public struct ComposePromptsRequest: Codable, Equatable, Sendable {
    public var mainLanguage: String?
    public var otherLanguages: [String]?
    public var transcribeCleanup: Bool
    public var transcribeStructure: Bool
    public var transcribePrompt: String?
    public var translateCleanup: Bool
    public var translateTarget: String?
    public var translatePrompt: String?
    public var notes: String?
    public var terms: [Term]?

    public init(
        mainLanguage: String? = nil,
        otherLanguages: [String]? = nil,
        transcribeCleanup: Bool = true,
        transcribeStructure: Bool = true,
        transcribePrompt: String? = nil,
        translateCleanup: Bool = true,
        translateTarget: String? = nil,
        translatePrompt: String? = nil,
        notes: String? = nil,
        terms: [Term]? = nil
    ) {
        self.mainLanguage = mainLanguage
        self.otherLanguages = otherLanguages
        self.transcribeCleanup = transcribeCleanup
        self.transcribeStructure = transcribeStructure
        self.transcribePrompt = transcribePrompt
        self.translateCleanup = translateCleanup
        self.translateTarget = translateTarget
        self.translatePrompt = translatePrompt
        self.notes = notes
        self.terms = terms
    }
}

/// Rendered shared Go system prompts for Chinese and English template sets.
public struct ComposePromptsResult: Codable, Equatable, Sendable {
    public var transcribeZH: String
    public var transcribeEN: String
    public var translateZH: String
    public var translateEN: String

    public init(transcribeZH: String = "", transcribeEN: String = "", translateZH: String = "", translateEN: String = "") {
        self.transcribeZH = transcribeZH
        self.transcribeEN = transcribeEN
        self.translateZH = translateZH
        self.translateEN = translateEN
    }
}

/// An earlier turn of a Rewrite conversation.
public struct CoreTurn: Codable, Equatable, Sendable {
    public var instruction: String
    public var source: String?
    public var title: String?
    public var answer: String

    public init(instruction: String, source: String?, title: String?, answer: String) {
        self.instruction = instruction
        self.source = source
        self.title = title
        self.answer = answer
    }
}

/// One feature's language-model step.
public struct ProcessRequest: Codable, Equatable, Sendable {
    public var task: String
    public var text: String
    public var typed: Bool?
    public var instruction: String?
    public var targetLanguage: String?
    public var mainLanguage: String
    public var otherLanguages: [String]?
    public var feature: CoreFeature
    public var notes: String?
    public var terms: [Term]?
    public var snippets: [Snippet]?
    public var previous: [CoreTurn]?
    public var before: String?
    public var summaryContext: String?
    public var provider: CoreProvider

    public init(
        task: String,
        text: String,
        typed: Bool? = nil,
        instruction: String? = nil,
        targetLanguage: String? = nil,
        mainLanguage: String,
        otherLanguages: [String]? = nil,
        feature: CoreFeature,
        notes: String? = nil,
        terms: [Term]? = nil,
        snippets: [Snippet]? = nil,
        previous: [CoreTurn]? = nil,
        before: String? = nil,
        summaryContext: String? = nil,
        provider: CoreProvider
    ) {
        self.task = task
        self.text = text
        self.typed = typed
        self.instruction = instruction
        self.targetLanguage = targetLanguage
        self.mainLanguage = mainLanguage
        self.otherLanguages = otherLanguages
        self.feature = feature
        self.notes = notes
        self.terms = terms
        self.snippets = snippets
        self.previous = previous
        self.before = before
        self.summaryContext = summaryContext
        self.provider = provider
    }
}

/// The step's answer.
public struct ProcessResult: Codable, Equatable, Sendable {
    public var text: String
    public var title: String?
    public var profile: String?
    public var degraded: Bool?
    public var warning: String?
    public var warningField: String?
    public var retried: Bool?
    public var promptTokens: Int?
    public var completionTokens: Int?
    public var latencyMillis: Int
    public var rotatedKey: String?
    /// MEAS-05: set by the app's local path only (the Go core never sends it); nil for every other route.
    public var local: LocalOutcome? = nil
}

/// MEAS-05: where a local Dictation's final text came from. No text. source: adopted (every part the 4B's), rejected (a release rule
/// refused a part), fallback (the 4B failed or was cut, or the Go core kept a part), not_called (the 4B was attached
/// but the core needed no model), not_attached (cleanup chosen, 4B not loaded), raw_only (cleanup off).
public struct LocalOutcome: Codable, Equatable, Sendable {
    public var source: String
    /// H4: why the text is not the full clean-up, for the history and the keyboard; nil when it is (or cleanup is off).
    public var skip: CleanupSkip? = nil
    /// Diagnostics: the 4B's state when a chosen clean-up did not run (LocalReadiness.Model.logKey); nil otherwise.
    public var cleanup: String? = nil
    /// Diagnostics: the rule or error of each part that was not cleaned, without the words it names.
    public var why: String? = nil
}

/// H4: why a local Dictation kept (some of) the recognised text instead of the clean-up.
public enum CleanupSkip: Codable, Equatable, Sendable {
    /// The 4B was not loaded: recognition only.
    case notLoaded
    /// Builds before 12-20 held the 4B's install for Low Power Mode or heat; kept so their history still decodes.
    case held(LocalEngines.Strain)
    /// A release rule refused the clean-up; the recognised wording was kept.
    case refused(Guard)
    /// P0 LOAD: the 4B was coming back after a release and was not ready within the take's wait: recognition only.
    case restoring
    /// The clean-up stopped at its limit before it finished.
    case cut
    /// The clean-up failed or gave nothing usable.
    case failed

    /// The release rules (Dictation.insertText), by what they protect.
    public enum Guard: String, Codable, Equatable, Sendable { case number, name, term, language, meaning, correction, omission }
}

extension CleanupSkip {
    /// The event-log name of this reason (metadata only), e.g. "refused:number" or "held:lowPower" (the daily report reads these).
    public var logKey: String {
        switch self {
        case .notLoaded: "notLoaded"
        case .held(let s): "held:\(s.rawValue)"
        case .restoring: "restoring"
        case .refused(let g): "refused:\(g.rawValue)"
        case .cut: "cut"
        case .failed: "failed"
        }
    }
}

extension CleanupSkip.Guard {
    /// The family of a refusal reason ("refused: digits changed: 12"); nil for an unusable answer (empty, no tag).
    /// shortcut: reads Dictation.insertText's reason strings (each pinned by aRefusedCleanupNamesItsGuard); carry a
    /// typed reason in LocalAnswer if those strings start to drift.
    public init?(reason: String) {
        func has(_ s: String...) -> Bool { s.contains { reason.contains($0) } }
        if has("digits changed", "number nobody said", "value changed", "unit changed", "code prefix dropped") { self = .number }
        else if has("translated") { self = .language }
        else if has("term changed") { self = .term }
        else if has("name dropped") { self = .name }
        else if has("correction reversed", "correction dropped", "correction repeats", "taken-back") { self = .correction }
        else if has("question dropped", "uncertainty dropped", "negation dropped", "negation added", "exclusion dropped", "designator dropped", "hedge dropped", "person flipped") { self = .meaning }
        else if has("too short", "sentence dropped") { self = .omission }
        else { return nil }
    }
}

/// A recording for a remote speech service.
public struct SpeechRequest: Codable, Equatable, Sendable {
    public var path: String
    public var preset: String?
    public var endpoint: String?
    public var model: String?
    public var key: String?
    public var appID: String?
    public var language: String?
    public var languageHints: [String]?
    public var prompt: String?
    public var terms: [Term]?
    public var speechTransport: String?

    public init(path: String, preset: String? = nil, endpoint: String? = nil, model: String? = nil,
                key: String? = nil, appID: String? = nil, language: String? = nil,
                languageHints: [String]? = nil, prompt: String? = nil,
                terms: [Term]? = nil, speechTransport: String? = nil) {
        self.path = path
        self.preset = preset
        self.endpoint = endpoint
        self.model = model
        self.key = key
        self.appID = appID
        self.language = language
        self.languageHints = languageHints
        self.prompt = prompt
        self.terms = terms
        self.speechTransport = speechTransport
    }
}

/// A remote speech service setup for connection testing and portable transfer.
public struct SpeechProvider: Codable, Equatable, Sendable {
    public var preset: String
    public var endpoint: String?
    public var model: String?
    public var key: String?
    public var appID: String?
    public var recognitionPrompt: String?
    public var speechTransport: String?

    public init(
        preset: String,
        endpoint: String? = nil,
        model: String? = nil,
        key: String? = nil,
        appID: String? = nil,
        recognitionPrompt: String? = nil,
        speechTransport: String? = nil
    ) {
        self.preset = preset
        self.endpoint = endpoint
        self.model = model
        self.key = key
        self.appID = appID
        self.recognitionPrompt = recognitionPrompt
        self.speechTransport = speechTransport
    }
}

/// Request asking Go core for driver-supported transports for a remote speech setup.
public struct SpeechTransportsRequest: Codable, Equatable, Sendable {
    public var preset: String
    public var endpoint: String?
    public var model: String?

    public init(preset: String, endpoint: String? = nil, model: String? = nil) {
        self.preset = preset
        self.endpoint = endpoint
        self.model = model
    }
}

/// Driver-supported speech transports and automatic defaults returned by Go core.
public struct SpeechTransportsResult: Codable, Equatable, Sendable {
    public var supported: [String]
    public var defaultLive: String
    public var defaultBatch: String

    public init(supported: [String], defaultLive: String, defaultBatch: String) {
        self.supported = supported
        self.defaultLive = defaultLive
        self.defaultBatch = defaultBatch
    }
}

/// A remote speech service the settings offer.
public struct SpeechPreset: Codable, Equatable, Hashable, Identifiable, Sendable {
    public var id: String
    public var name: String
    public var transport: String?
    public var endpoint: String?
    public var restEndpoint: String?
    public var models: [String]?
    public var defaultModel: String?
    public var keyOptional: Bool?
    public var appID: Bool?
    public var keyURL: String?
    public var supportsContext: Bool?
    public var batchCodec: String?
    public var maxPromptBytes: Int?

    public init(
        id: String,
        name: String,
        transport: String? = nil,
        endpoint: String? = nil,
        restEndpoint: String? = nil,
        models: [String]? = nil,
        defaultModel: String? = nil,
        keyOptional: Bool? = nil,
        appID: Bool? = nil,
        keyURL: String? = nil,
        supportsContext: Bool? = nil,
        batchCodec: String? = nil,
        maxPromptBytes: Int? = nil
    ) {
        self.id = id
        self.name = name
        self.transport = transport
        self.endpoint = endpoint
        self.restEndpoint = restEndpoint
        self.models = models
        self.defaultModel = defaultModel
        self.keyOptional = keyOptional
        self.appID = appID
        self.keyURL = keyURL
        self.supportsContext = supportsContext
        self.batchCodec = batchCodec
        self.maxPromptBytes = maxPromptBytes
    }
}

/// Honest ASR capability classification for Dictionary -> Speech context (`识别上下文`).
/// Derived directly from Go `speech_presets.json` (`supportsContext` + `maxPromptBytes`).
public enum SpeechContextCapability: Equatable, Sendable {
    case supported
    case sharedCap(bytes: Int)
    case unsupported

    public static func resolve(
        engine: SpeechEngineKind,
        localModel: LocalSpeechModelID = .appleSpeech,
        preset: SpeechPreset?
    ) -> SpeechContextCapability {
        if engine == .localANE {
            return LocalSpeechModelCatalog.descriptor(for: .qwen3ASR17BANE).contextCapability
        }
        if engine == .onDevice {
            return LocalSpeechModelCatalog.descriptor(for: localModel).contextCapability
        }
        guard engine == .remote, let preset else {
            return .unsupported
        }
        guard preset.supportsContext == true else {
            return .unsupported
        }
        if let maxBytes = preset.maxPromptBytes, maxBytes > 0, maxBytes <= 1024 {
            return .sharedCap(bytes: maxBytes)
        }
        return .supported
    }
}

/// A remote speech service's text.
public struct SpeechResult: Codable, Equatable, Sendable {
    public var text: String
    public var language: String?
    public var model: String?
    public var latencyMillis: Int
    public var audioReport: AudioCleanReport?
    public var segments: [KotoSpeakerSegment]?

    public init(
        text: String,
        language: String? = nil,
        model: String? = nil,
        latencyMillis: Int = 0,
        audioReport: AudioCleanReport? = nil,
        segments: [KotoSpeakerSegment]? = nil
    ) {
        self.text = text
        self.language = language
        self.model = model
        self.latencyMillis = latencyMillis
        self.audioReport = audioReport
        self.segments = segments
    }
}

/// Wire note/bookmark passed to Go `meeting.summarize` / `meeting.summarize.start`.
public struct CoreSessionNote: Codable, Equatable, Sendable {
    public var timestampMS: Int64
    public var kind: String?
    public var text: String?

    public init(timestampMS: Int64, kind: String? = nil, text: String? = nil) {
        self.timestampMS = max(0, timestampMS)
        self.kind = kind
        self.text = text
    }

    public init(from note: KotoSessionNote) {
        self.timestampMS = max(0, note.timestampMs)
        self.kind = note.kind.rawValue
        self.text = note.text.isEmpty ? nil : note.text
    }
}

/// One chronological recording input when synthesizing a combined summary across multiple sessions.
public struct MeetingSummarySource: Codable, Equatable, Sendable {
    public var id: String?
    public var title: String?
    public var dateLabel: String?
    public var durationMS: Int64?
    public var segments: [KotoSpeakerSegment]?
    public var transcript: String?
    public var speakerNames: [String: String]?
    public var notes: [CoreSessionNote]?

    public init(
        id: String? = nil,
        title: String? = nil,
        dateLabel: String? = nil,
        durationMS: Int64? = nil,
        segments: [KotoSpeakerSegment]? = nil,
        transcript: String? = nil,
        speakerNames: [String: String]? = nil,
        notes: [CoreSessionNote]? = nil
    ) {
        self.id = id
        self.title = title
        self.dateLabel = dateLabel
        self.durationMS = durationMS
        self.segments = segments
        self.transcript = transcript
        self.speakerNames = speakerNames
        self.notes = notes
    }
}

/// Request to generate a structured meeting summary via Go core `meeting.summarize`
/// or `meeting.summarize.start`.
public struct MeetingSummaryRequest: Codable, Equatable, Sendable {
    public var segments: [KotoSpeakerSegment]?
    public var transcript: String?
    public var speakerNames: [String: String]?
    public var durationMS: Int64?
    public var mainLanguage: String?
    public var prompt: String?
    public var templateID: String?
    public var instruction: String?
    public var notes: [CoreSessionNote]?
    public var sources: [MeetingSummarySource]?
    public var provider: CoreProvider

    public init(
        segments: [KotoSpeakerSegment]? = nil,
        transcript: String? = nil,
        speakerNames: [String: String]? = nil,
        durationMS: Int64? = nil,
        mainLanguage: String? = nil,
        prompt: String? = nil,
        templateID: String? = nil,
        instruction: String? = nil,
        notes: [CoreSessionNote]? = nil,
        sources: [MeetingSummarySource]? = nil,
        provider: CoreProvider
    ) {
        self.segments = segments
        self.transcript = transcript
        self.speakerNames = speakerNames
        self.durationMS = durationMS
        self.mainLanguage = mainLanguage
        self.prompt = prompt
        self.templateID = templateID
        self.instruction = instruction
        self.notes = notes
        self.sources = sources
        self.provider = provider
    }
}

/// Structured meeting summary returned by Go core `meeting.summarize` and completed
/// `meeting.summarize.poll` calls.
public struct MeetingSummaryResult: Codable, Equatable, Sendable {
    public var title: String
    public var body: String
    public var takeaways: [String]?
    public var todos: [String]?
    public var latencyMillis: Int
    public var rotatedKey: String?

    public init(
        title: String,
        body: String,
        takeaways: [String]? = nil,
        todos: [String]? = nil,
        latencyMillis: Int = 0,
        rotatedKey: String? = nil
    ) {
        self.title = title
        self.body = body
        self.takeaways = takeaways
        self.todos = todos
        self.latencyMillis = latencyMillis
        self.rotatedKey = rotatedKey
    }
}

public struct MeetingSummaryStartResult: Codable, Equatable, Sendable {
    public var jobID: String

    public init(jobID: String) {
        self.jobID = jobID
    }
}

public struct MeetingSummaryPollRequest: Codable, Equatable, Sendable {
    public var jobID: String
    public var afterSeq: UInt64?
    public var waitMS: Int?

    public init(jobID: String, afterSeq: UInt64? = nil, waitMS: Int? = nil) {
        self.jobID = jobID
        self.afterSeq = afterSeq
        self.waitMS = waitMS
    }
}

public struct MeetingSummaryDraft: Codable, Equatable, Sendable {
    public var title: String?
    public var body: String?
    public var takeaways: [String]?
    public var todos: [String]?

    public init(
        title: String? = nil,
        body: String? = nil,
        takeaways: [String]? = nil,
        todos: [String]? = nil
    ) {
        self.title = title
        self.body = body
        self.takeaways = takeaways
        self.todos = todos
    }
}

public struct MeetingSummaryPollResult: Codable, Equatable, Sendable {
    public var seq: UInt64
    public var done: Bool
    public var draft: MeetingSummaryDraft?
    public var result: MeetingSummaryResult?
    public var error: String?
    public var errorCode: String?
    public var errorField: String?

    public init(
        seq: UInt64 = 0,
        done: Bool = false,
        draft: MeetingSummaryDraft? = nil,
        result: MeetingSummaryResult? = nil,
        error: String? = nil,
        errorCode: String? = nil,
        errorField: String? = nil
    ) {
        self.seq = seq
        self.done = done
        self.draft = draft
        self.result = result
        self.error = error
        self.errorCode = errorCode
        self.errorField = errorField
    }
}

public struct MeetingSummaryCancelRequest: Codable, Equatable, Sendable {
    public var jobID: String

    public init(jobID: String) {
        self.jobID = jobID
    }
}

public struct MeetingSummaryCancelResult: Codable, Equatable, Sendable {
    public var cancelled: Bool

    public init(cancelled: Bool) {
        self.cancelled = cancelled
    }
}

public enum MeetingSummaryStreamEvent: Equatable, Sendable {
    case draft(MeetingSummaryDraft)
    case completed(MeetingSummaryResult)
}

public struct MeetingFollowUpMessage: Codable, Equatable, Sendable {
    public var role: String
    public var content: String

    public init(role: String, content: String) {
        self.role = role
        self.content = content
    }
}

public struct MeetingFollowUpRequest: Codable, Equatable, Sendable {
    public var segments: [KotoSpeakerSegment]?
    public var transcript: String?
    public var speakerNames: [String: String]?
    public var summaryTitle: String?
    public var summaryBody: String?
    public var takeaways: [String]?
    public var todos: [String]?
    public var history: [MeetingFollowUpMessage]?
    public var question: String
    public var mainLanguage: String?
    public var provider: CoreProvider

    public init(
        segments: [KotoSpeakerSegment]? = nil,
        transcript: String? = nil,
        speakerNames: [String: String]? = nil,
        summaryTitle: String? = nil,
        summaryBody: String? = nil,
        takeaways: [String]? = nil,
        todos: [String]? = nil,
        history: [MeetingFollowUpMessage]? = nil,
        question: String,
        mainLanguage: String? = nil,
        provider: CoreProvider
    ) {
        self.segments = segments
        self.transcript = transcript
        self.speakerNames = speakerNames
        self.summaryTitle = summaryTitle
        self.summaryBody = summaryBody
        self.takeaways = takeaways
        self.todos = todos
        self.history = history
        self.question = question
        self.mainLanguage = mainLanguage
        self.provider = provider
    }
}

public struct MeetingFollowUpResult: Codable, Equatable, Sendable {
    public var answer: String
    public var model: String?
    public var latencyMillis: Int
    public var rotatedKey: String?

    public init(answer: String, model: String? = nil, latencyMillis: Int = 0, rotatedKey: String? = nil) {
        self.answer = answer
        self.model = model
        self.latencyMillis = latencyMillis
        self.rotatedKey = rotatedKey
    }
}

/// A language model service the settings offer.
public struct Preset: Codable, Equatable, Hashable, Identifiable, Sendable {
    public var id: String
    public var name: String
    public var baseURL: String?
    public var keyOptional: Bool?
    public var signIn: Bool?
    public var models: [String]?
    public var defaultModel: String?
    public var keyURL: String?

    public init(
        id: String,
        name: String,
        baseURL: String? = nil,
        keyOptional: Bool? = nil,
        signIn: Bool? = nil,
        models: [String]? = nil,
        defaultModel: String? = nil,
        keyURL: String? = nil
    ) {
        self.id = id
        self.name = name
        self.baseURL = baseURL
        self.keyOptional = keyOptional
        self.signIn = signIn
        self.models = models
        self.defaultModel = defaultModel
        self.keyURL = keyURL
    }
}

/// A language the pickers offer.
public struct Language: Codable, Equatable, Hashable, Identifiable, Sendable {
    public var code: String
    public var name: String
    public var chinese: String
    public var native: String?

    public var id: String { code }

    /// The name to show in the app's language (Simplified Chinese or
    /// English).
    public func displayName(chinese useChinese: Bool) -> String {
        useChinese && !chinese.isEmpty ? chinese : name
    }
}

/// A connection test's result.
public struct TestResult: Codable, Equatable, Sendable {
    public var latencyMillis: Int
    public var rotatedKey: String?

    public init(latencyMillis: Int = 0, rotatedKey: String? = nil) {
        self.latencyMillis = latencyMillis
        self.rotatedKey = rotatedKey
    }
}

// MARK: - OpenAI (Codex) OAuth & MCP Connector Wire Types

public struct CodexAuthStartRequest: Codable, Equatable, Sendable {
    public var promptLogin: Bool
    public var hostID: String?
    public var existingClientID: String?
    public var appName: String?

    public init(
        promptLogin: Bool = false,
        hostID: String? = nil,
        existingClientID: String? = nil,
        appName: String? = nil
    ) {
        self.promptLogin = promptLogin
        self.hostID = hostID
        self.existingClientID = existingClientID
        self.appName = appName
    }
}

public struct CodexAuthStartResult: Codable, Equatable, Sendable {
    public var sessionID: String
    public var authorizeURL: String
    public var redirectURI: String
    public var state: String
    public var verifier: String
    public var hostID: String?
    public var mode: String?

    public init(
        sessionID: String,
        authorizeURL: String,
        redirectURI: String,
        state: String,
        verifier: String,
        hostID: String? = nil,
        mode: String? = nil
    ) {
        self.sessionID = sessionID
        self.authorizeURL = authorizeURL
        self.redirectURI = redirectURI
        self.state = state
        self.verifier = verifier
        self.hostID = hostID
        self.mode = mode
    }
}

public struct CodexAuthWaitRequest: Codable, Equatable, Sendable {
    public var sessionID: String
    public init(sessionID: String) { self.sessionID = sessionID }
}

public struct CodexAuthExchangeRequest: Codable, Equatable, Sendable {
    public var sessionID: String?
    public var input: String
    public var redirectURI: String?
    public var state: String?
    public var verifier: String?
    public var hostID: String?
    public var mode: String?

    public init(
        sessionID: String? = nil,
        input: String,
        redirectURI: String? = nil,
        state: String? = nil,
        verifier: String? = nil,
        hostID: String? = nil,
        mode: String? = nil
    ) {
        self.sessionID = sessionID
        self.input = input
        self.redirectURI = redirectURI
        self.state = state
        self.verifier = verifier
        self.hostID = hostID
        self.mode = mode
    }
}

public struct CodexAuthCancelRequest: Codable, Equatable, Sendable {
    public var sessionID: String
    public init(sessionID: String = "") { self.sessionID = sessionID }
}

public struct CodexAuthStatusRequest: Codable, Equatable, Sendable {
    public var item: String
    public init(item: String) { self.item = item }
}

public struct CodexAuthResult: Codable, Equatable, Sendable {
    public var item: String
    public var email: String?
    public var accountID: String?
    public var mode: String?
    public var clientID: String?
    public var hostID: String?

    public init(
        item: String,
        email: String? = nil,
        accountID: String? = nil,
        mode: String? = nil,
        clientID: String? = nil,
        hostID: String? = nil
    ) {
        self.item = item
        self.email = email
        self.accountID = accountID
        self.mode = mode
        self.clientID = clientID
        self.hostID = hostID
    }
}

public struct CodexAuthStatusResult: Codable, Equatable, Sendable {
    public var signedIn: Bool
    public var email: String?
    public var accountID: String?
    public var mode: String?
    public var clientID: String?
    public var hostID: String?

    public init(
        signedIn: Bool,
        email: String? = nil,
        accountID: String? = nil,
        mode: String? = nil,
        clientID: String? = nil,
        hostID: String? = nil
    ) {
        self.signedIn = signedIn
        self.email = email
        self.accountID = accountID
        self.mode = mode
        self.clientID = clientID
        self.hostID = hostID
    }
}

// MARK: - Generic Provider OAuth PKCE Wire Types (OpenRouter, OpenAI SIWC)

public struct ProviderAuthStartRequest: Codable, Equatable, Sendable {
    public var provider: String
    public var promptLogin: Bool
    public var hostID: String?
    public var existingClientID: String?
    public var appName: String?

    public init(
        provider: String,
        promptLogin: Bool = false,
        hostID: String? = nil,
        existingClientID: String? = nil,
        appName: String? = nil
    ) {
        self.provider = provider
        self.promptLogin = promptLogin
        self.hostID = hostID
        self.existingClientID = existingClientID
        self.appName = appName
    }
}

public struct ProviderAuthStartResult: Codable, Equatable, Sendable {
    public var sessionID: String
    public var provider: String
    public var authorizeURL: String
    public var redirectURI: String
    public var state: String
    public var verifier: String
    public var hostID: String?
    public var mode: String?

    public init(
        sessionID: String,
        provider: String,
        authorizeURL: String,
        redirectURI: String,
        state: String,
        verifier: String,
        hostID: String? = nil,
        mode: String? = nil
    ) {
        self.sessionID = sessionID
        self.provider = provider
        self.authorizeURL = authorizeURL
        self.redirectURI = redirectURI
        self.state = state
        self.verifier = verifier
        self.hostID = hostID
        self.mode = mode
    }
}

public struct ProviderAuthWaitRequest: Codable, Equatable, Sendable {
    public var sessionID: String
    public init(sessionID: String) { self.sessionID = sessionID }
}

public struct ProviderAuthExchangeRequest: Codable, Equatable, Sendable {
    public var sessionID: String?
    public var provider: String?
    public var input: String
    public var redirectURI: String?
    public var state: String?
    public var verifier: String?
    public var hostID: String?
    public var mode: String?

    public init(
        sessionID: String? = nil,
        provider: String? = nil,
        input: String,
        redirectURI: String? = nil,
        state: String? = nil,
        verifier: String? = nil,
        hostID: String? = nil,
        mode: String? = nil
    ) {
        self.sessionID = sessionID
        self.provider = provider
        self.input = input
        self.redirectURI = redirectURI
        self.state = state
        self.verifier = verifier
        self.hostID = hostID
        self.mode = mode
    }
}

public struct ProviderAuthCancelRequest: Codable, Equatable, Sendable {
    public var sessionID: String
    public init(sessionID: String = "") { self.sessionID = sessionID }
}

public struct ProviderAuthResult: Codable, Equatable, Sendable {
    public var provider: String
    public var credentialKind: String
    public var secret: String
    public var userID: String?
    public var email: String?
    public var accountID: String?
    public var mode: String?
    public var clientID: String?
    public var hostID: String?

    public init(
        provider: String,
        credentialKind: String,
        secret: String,
        userID: String? = nil,
        email: String? = nil,
        accountID: String? = nil,
        mode: String? = nil,
        clientID: String? = nil,
        hostID: String? = nil
    ) {
        self.provider = provider
        self.credentialKind = credentialKind
        self.secret = secret
        self.userID = userID
        self.email = email
        self.accountID = accountID
        self.mode = mode
        self.clientID = clientID
        self.hostID = hostID
    }
}

public struct MCPOAuthStartRequest: Codable, Equatable, Sendable {
    public var endpoint: String
    public var clientName: String?
    public var clientID: String?

    public init(endpoint: String, clientName: String? = "Voxt iOS", clientID: String? = nil) {
        self.endpoint = endpoint
        self.clientName = clientName
        self.clientID = clientID
    }
}

public struct MCPOAuthStartResult: Codable, Equatable, Sendable {
    public var sessionID: String
    public var authorizeURL: String
    public var redirectURI: String
    public var state: String
    public var verifier: String
    public var clientID: String
    public var clientSecret: String?
    public var tokenEndpoint: String
    public var resource: String?

    public init(
        sessionID: String,
        authorizeURL: String,
        redirectURI: String,
        state: String,
        verifier: String,
        clientID: String,
        clientSecret: String? = nil,
        tokenEndpoint: String,
        resource: String? = nil
    ) {
        self.sessionID = sessionID
        self.authorizeURL = authorizeURL
        self.redirectURI = redirectURI
        self.state = state
        self.verifier = verifier
        self.clientID = clientID
        self.clientSecret = clientSecret
        self.tokenEndpoint = tokenEndpoint
        self.resource = resource
    }
}

public struct MCPOAuthWaitRequest: Codable, Equatable, Sendable {
    public var sessionID: String
    public init(sessionID: String) { self.sessionID = sessionID }
}

public struct MCPOAuthExchangeRequest: Codable, Equatable, Sendable {
    public var sessionID: String?
    public var input: String
    public var tokenEndpoint: String?
    public var clientID: String?
    public var clientSecret: String?
    public var redirectURI: String?
    public var state: String?
    public var verifier: String?
    public var resource: String?

    public init(
        sessionID: String? = nil,
        input: String,
        tokenEndpoint: String? = nil,
        clientID: String? = nil,
        clientSecret: String? = nil,
        redirectURI: String? = nil,
        state: String? = nil,
        verifier: String? = nil,
        resource: String? = nil
    ) {
        self.sessionID = sessionID
        self.input = input
        self.tokenEndpoint = tokenEndpoint
        self.clientID = clientID
        self.clientSecret = clientSecret
        self.redirectURI = redirectURI
        self.state = state
        self.verifier = verifier
        self.resource = resource
    }
}

public struct MCPOAuthRefreshRequest: Codable, Equatable, Sendable {
    public var tokenEndpoint: String
    public var clientID: String
    public var clientSecret: String?
    public var refreshToken: String
    public var resource: String?

    public init(tokenEndpoint: String, clientID: String, clientSecret: String? = nil, refreshToken: String, resource: String? = nil) {
        self.tokenEndpoint = tokenEndpoint
        self.clientID = clientID
        self.clientSecret = clientSecret
        self.refreshToken = refreshToken
        self.resource = resource
    }
}

public struct MCPOAuthCancelRequest: Codable, Equatable, Sendable {
    public var sessionID: String?
    public init(sessionID: String? = nil) { self.sessionID = sessionID }
}

/// Stored inside Keychain (`KeyAccount.mcp(serverID)`) as JSON for OAuth-connected MCP apps.
public struct MCPOAuthTokenBundle: Codable, Equatable, Sendable {
    public var accessToken: String
    public var refreshToken: String?
    public var tokenType: String?
    public var expiresAt: Int64?
    public var scope: String?
    public var tokenEndpoint: String?
    public var clientID: String?
    public var clientSecret: String?
    public var resource: String?

    public init(
        accessToken: String,
        refreshToken: String? = nil,
        tokenType: String? = nil,
        expiresAt: Int64? = nil,
        scope: String? = nil,
        tokenEndpoint: String? = nil,
        clientID: String? = nil,
        clientSecret: String? = nil,
        resource: String? = nil
    ) {
        self.accessToken = accessToken
        self.refreshToken = refreshToken
        self.tokenType = tokenType
        self.expiresAt = expiresAt
        self.scope = scope
        self.tokenEndpoint = tokenEndpoint
        self.clientID = clientID
        self.clientSecret = clientSecret
        self.resource = resource
    }
}

public struct MCPToolsListRequest: Codable, Equatable, Sendable {
    public var endpoint: String
    public var headers: [String: String]?

    public init(endpoint: String, headers: [String: String]? = nil) {
        self.endpoint = endpoint
        self.headers = headers
    }
}

public struct MCPToolWire: Codable, Equatable, Sendable {
    public var name: String
    public var title: String?
    public var description: String?
    public var inputSchemaJSON: String?
    public var readOnlyHint: Bool?
    public var destructiveHint: Bool?

    public init(
        name: String,
        title: String? = nil,
        description: String? = nil,
        inputSchemaJSON: String? = nil,
        readOnlyHint: Bool? = nil,
        destructiveHint: Bool? = nil
    ) {
        self.name = name
        self.title = title
        self.description = description
        self.inputSchemaJSON = inputSchemaJSON
        self.readOnlyHint = readOnlyHint
        self.destructiveHint = destructiveHint
    }
}

public struct MCPToolsListResult: Codable, Equatable, Sendable {
    public var serverName: String?
    public var tools: [MCPToolWire]
    public var unauthorized: Bool?

    public init(serverName: String? = nil, tools: [MCPToolWire] = [], unauthorized: Bool? = nil) {
        self.serverName = serverName
        self.tools = tools
        self.unauthorized = unauthorized
    }
}

public struct MCPToolsCallRequest: Codable, Equatable, Sendable {
    public var endpoint: String
    public var headers: [String: String]?
    public var toolName: String
    public var argumentsJSON: String?

    public init(endpoint: String, headers: [String: String]? = nil, toolName: String, argumentsJSON: String? = nil) {
        self.endpoint = endpoint
        self.headers = headers
        self.toolName = toolName
        self.argumentsJSON = argumentsJSON
    }
}

public struct MCPToolsCallResult: Codable, Equatable, Sendable {
    public var resultJSON: String?
    public var isError: Bool?
    public var unauthorized: Bool?

    public init(resultJSON: String? = nil, isError: Bool? = nil, unauthorized: Bool? = nil) {
        self.resultJSON = resultJSON
        self.isError = isError
        self.unauthorized = unauthorized
    }
}

/// Preconnects the configured language model endpoint while recording is active.
public struct WarmupRequest: Codable, Equatable, Sendable {
    public var provider: CoreProvider?

    public init(provider: CoreProvider?) {
        self.provider = provider
    }
}

public struct WarmupResult: Codable, Equatable, Sendable {
    public var warmed: Bool
    public var latencyMillis: Int

    public init(warmed: Bool, latencyMillis: Int = 0) {
        self.warmed = warmed
        self.latencyMillis = latencyMillis
    }
}

/// Opens a live streaming ASR session in the Go core when the provider supports it.
public struct StreamStartRequest: Codable, Equatable, Sendable {
    public var preset: String?
    public var endpoint: String?
    public var model: String?
    public var key: String?
    public var appID: String?
    public var language: String?
    public var languageHints: [String]?
    public var prompt: String?
    public var terms: [Term]?
    public var enableSpeakerDiarization: Bool?
    public var speechTransport: String?

    public init(
        preset: String? = nil,
        endpoint: String? = nil,
        model: String? = nil,
        key: String? = nil,
        appID: String? = nil,
        language: String? = nil,
        languageHints: [String]? = nil,
        prompt: String? = nil,
        terms: [Term]? = nil,
        enableSpeakerDiarization: Bool? = nil,
        speechTransport: String? = nil
    ) {
        self.preset = preset
        self.endpoint = endpoint
        self.model = model
        self.key = key
        self.appID = appID
        self.language = language
        self.languageHints = languageHints
        self.prompt = prompt
        self.terms = terms
        self.enableSpeakerDiarization = enableSpeakerDiarization
        self.speechTransport = speechTransport
    }
}

public struct StreamStartResult: Codable, Equatable, Sendable {
    public var streaming: Bool
    public var streamID: String?

    public init(streaming: Bool, streamID: String? = nil) {
        self.streaming = streaming
        self.streamID = streamID
    }
}

public struct StreamPushRequest: Codable, Equatable, Sendable {
    public var streamID: String
    public var pcmBase64: String

    public init(streamID: String, pcmBase64: String) {
        self.streamID = streamID
        self.pcmBase64 = pcmBase64
    }
}

public struct StreamPushResult: Codable, Equatable, Sendable {
    public var bytesSent: Int
    public var partial: String?
    public var segments: [KotoSpeakerSegment]?

    public init(bytesSent: Int, partial: String? = nil, segments: [KotoSpeakerSegment]? = nil) {
        self.bytesSent = bytesSent
        self.partial = partial
        self.segments = segments
    }
}

public struct StreamFinishRequest: Codable, Equatable, Sendable {
    public var streamID: String

    public init(streamID: String) {
        self.streamID = streamID
    }
}

public struct StreamCancelRequest: Codable, Equatable, Sendable {
    public var streamID: String

    public init(streamID: String) {
        self.streamID = streamID
    }
}

public struct StreamCancelResult: Codable, Equatable, Sendable {
    public var closed: Bool

    public init(closed: Bool) {
        self.closed = closed
    }
}

/// Request to run the shared Go noise-floor-adaptive audio front-end over 16 kHz mono PCM16.
public struct AudioCleanRequest: Codable, Equatable, Sendable {
    public var pcmBase64: String
    public var sampleRate: Int?
    public var profile: String?

    public init(pcmBase64: String, sampleRate: Int? = Recording.sampleRate, profile: String? = nil) {
        self.pcmBase64 = pcmBase64
        self.sampleRate = sampleRate
        self.profile = profile
    }
}

/// Acoustic metrics reported by the shared Go audio front-end.
public struct AudioCleanReport: Codable, Equatable, Sendable {
    public var highPassHz: Double
    public var preFloorDB: Double?
    public var preSpeechDB: Double?
    public var preSNRDB: Double?
    public var floorDB: Double
    public var speechDB: Double
    public var postSNRDB: Double?
    public var peakDB: Double
    public var gainDB: Double
    public var maxUpGainDB: Double
    public var gainCapReason: String?
    public var limited: Int
    public var clipped: Int
    public var denoiseWetMix: Double?
    public var denoiseBypassed: Bool?
    public var denoiseTrigger: String?
    public var vadSidechain: Bool?
    public var vadSuppressed: Bool?
    public var processMs: Double?
    public var audioMs: Int?
    public var rtf: Double?
    public var activeSpeechRatio: Double?
    public var streaming: Bool?

    public init(
        highPassHz: Double = 95,
        preFloorDB: Double? = nil,
        preSpeechDB: Double? = nil,
        preSNRDB: Double? = nil,
        floorDB: Double = -120,
        speechDB: Double = -120,
        postSNRDB: Double? = nil,
        peakDB: Double = -120,
        gainDB: Double = 0,
        maxUpGainDB: Double = 0,
        gainCapReason: String? = nil,
        limited: Int = 0,
        clipped: Int = 0,
        denoiseWetMix: Double? = nil,
        denoiseBypassed: Bool? = nil,
        denoiseTrigger: String? = nil,
        vadSidechain: Bool? = nil,
        vadSuppressed: Bool? = nil,
        processMs: Double? = nil,
        audioMs: Int? = nil,
        rtf: Double? = nil,
        activeSpeechRatio: Double? = nil,
        streaming: Bool? = nil
    ) {
        self.highPassHz = highPassHz
        self.preFloorDB = preFloorDB
        self.preSpeechDB = preSpeechDB
        self.preSNRDB = preSNRDB
        self.floorDB = floorDB
        self.speechDB = speechDB
        self.postSNRDB = postSNRDB
        self.peakDB = peakDB
        self.gainDB = gainDB
        self.maxUpGainDB = maxUpGainDB
        self.gainCapReason = gainCapReason
        self.limited = limited
        self.clipped = clipped
        self.denoiseWetMix = denoiseWetMix
        self.denoiseBypassed = denoiseBypassed
        self.denoiseTrigger = denoiseTrigger
        self.vadSidechain = vadSidechain
        self.vadSuppressed = vadSuppressed
        self.processMs = processMs
        self.audioMs = audioMs
        self.rtf = rtf
        self.activeSpeechRatio = activeSpeechRatio
        self.streaming = streaming
    }

    /// Formats structured acoustic fields for `DiagnosticsLog` (`audio.dsp`).
    public func diagnosticFields(path: String) -> [String: String] {
        func f1(_ v: Double) -> String { String(format: "%.1f", v) }
        func f2(_ v: Double) -> String { String(format: "%.2f", v) }
        var out: [String: String] = [
            "path": path,
            "hpfHz": f1(highPassHz),
            "postFloorDB": f1(floorDB),
            "speechDB": f1(speechDB),
            "peakDB": f1(peakDB),
            "gainDB": String(format: "%+.1f", gainDB),
            "maxUpDB": f1(maxUpGainDB),
            "limited": "\(limited)",
            "clipped": "\(clipped)",
        ]
        if let preFloorDB {
            out["preFloorDB"] = f1(preFloorDB)
            out["noiseDropDB"] = String(format: "%+.1f", preFloorDB - floorDB)
        }
        if let preSpeechDB {
            out["preSpeechDB"] = f1(preSpeechDB)
        }
        if let preSNRDB {
            out["preSNRDB"] = f1(preSNRDB)
        }
        if let postSNRDB {
            out["postSNRDB"] = f1(postSNRDB)
            if let preSNRDB {
                out["snrGainDB"] = String(format: "%+.1f", postSNRDB - preSNRDB)
            }
        }
        if let gainCapReason, !gainCapReason.isEmpty {
            out["gainCap"] = gainCapReason
        }
        if let denoiseBypassed {
            out["bypassed"] = denoiseBypassed ? "true" : "false"
        }
        if let denoiseTrigger, !denoiseTrigger.isEmpty {
            out["trigger"] = denoiseTrigger
        }
        if let denoiseWetMix {
            out["wetMix"] = f2(denoiseWetMix)
        }
        if let vadSidechain {
            out["vadSidechain"] = vadSidechain ? "true" : "false"
        }
        if let vadSuppressed, vadSuppressed {
            out["vadSuppressed"] = "true"
        }
        if let processMs {
            out["dspMs"] = f1(processMs)
        }
        if let audioMs {
            out["audioMs"] = "\(audioMs)"
        }
        if let rtf {
            out["rtf"] = String(format: "%.3f", rtf)
        }
        if let activeSpeechRatio {
            out["activeSpeechPct"] = "\(Int((activeSpeechRatio * 100).rounded()))%"
        }
        return out
    }
}

/// Cleaned PCM16 output and report from `audio.clean`.
public struct AudioCleanResult: Codable, Equatable, Sendable {
    public var pcmBase64: String
    public var report: AudioCleanReport

    public init(pcmBase64: String, report: AudioCleanReport = AudioCleanReport()) {
        self.pcmBase64 = pcmBase64
        self.report = report
    }
}
