import Foundation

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
    public var structure: Bool?
    public var prompt: String?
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
    public var provider: CoreProvider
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
        if has("digits changed", "number nobody said", "value changed", "unit changed") { self = .number }
        else if has("translated") { self = .language }
        else if has("term changed") { self = .term }
        else if has("name dropped") { self = .name }
        else if has("correction reversed", "taken-back") { self = .correction }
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
    public var prompt: String?
    public var terms: [Term]?

    public init(path: String, preset: String? = nil, endpoint: String? = nil, model: String? = nil,
                key: String? = nil, appID: String? = nil, language: String? = nil, prompt: String? = nil,
                terms: [Term]? = nil) {
        self.path = path
        self.preset = preset
        self.endpoint = endpoint
        self.model = model
        self.key = key
        self.appID = appID
        self.language = language
        self.prompt = prompt
        self.terms = terms
    }
}

/// A remote speech service setup for connection testing.
public struct SpeechProvider: Codable, Equatable, Sendable {
    public var preset: String
    public var endpoint: String?
    public var model: String?
    public var key: String?
    public var appID: String?

    public init(preset: String, endpoint: String? = nil, model: String? = nil, key: String? = nil, appID: String? = nil) {
        self.preset = preset
        self.endpoint = endpoint
        self.model = model
        self.key = key
        self.appID = appID
    }
}

/// A remote speech service the settings offer.
public struct SpeechPreset: Codable, Equatable, Hashable, Identifiable, Sendable {
    public var id: String
    public var name: String
    public var endpoint: String?
    public var models: [String]?
    public var defaultModel: String?
    public var keyOptional: Bool?
    public var appID: Bool?
    public var keyURL: String?
}

/// A remote speech service's text.
public struct SpeechResult: Codable, Equatable, Sendable {
    public var text: String
    public var language: String?
    public var model: String?
    public var latencyMillis: Int
}

/// A language model service the settings offer.
public struct Preset: Codable, Equatable, Hashable, Identifiable, Sendable {
    public var id: String
    public var name: String
    public var baseURL: String?
    public var keyOptional: Bool?
    public var models: [String]?
    public var defaultModel: String?
    public var keyURL: String?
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
}

/// Request to run the shared Go audio front-end (`dsp.ProcessFile`) over 16 kHz mono PCM16.
public struct AudioCleanRequest: Codable, Equatable, Sendable {
    public var pcmBase64: String
    public var sampleRate: Int?

    public init(pcmBase64: String, sampleRate: Int? = Recording.sampleRate) {
        self.pcmBase64 = pcmBase64
        self.sampleRate = sampleRate
    }
}

/// Acoustic metrics reported by the shared Go `dsp.ProcessFile` front-end.
public struct AudioCleanReport: Codable, Equatable, Sendable {
    public var highPass: Bool
    public var level: Bool
    public var floorDB: Double
    public var speechDB: Double
    public var peakDB: Double
    public var gainDB: Double
    public var limited: Int
    public var clipped: Int
    public var denoiseBypassed: Bool
    public var denoiseWetMix: Double
    public var denoiseTrigger: String?
    public var vadSidechain: Bool
    public var preFloorDB: Double
    public var preSNRDB: Double
    public var postSNRDB: Double
    public var noiseDropDB: Double

    public init(
        highPass: Bool = true,
        level: Bool = true,
        floorDB: Double = -120,
        speechDB: Double = -120,
        peakDB: Double = -120,
        gainDB: Double = 0,
        limited: Int = 0,
        clipped: Int = 0,
        denoiseBypassed: Bool = true,
        denoiseWetMix: Double = 0,
        denoiseTrigger: String? = nil,
        vadSidechain: Bool = false,
        preFloorDB: Double = -120,
        preSNRDB: Double = 0,
        postSNRDB: Double = 0,
        noiseDropDB: Double = 0
    ) {
        self.highPass = highPass
        self.level = level
        self.floorDB = floorDB
        self.speechDB = speechDB
        self.peakDB = peakDB
        self.gainDB = gainDB
        self.limited = limited
        self.clipped = clipped
        self.denoiseBypassed = denoiseBypassed
        self.denoiseWetMix = denoiseWetMix
        self.denoiseTrigger = denoiseTrigger
        self.vadSidechain = vadSidechain
        self.preFloorDB = preFloorDB
        self.preSNRDB = preSNRDB
        self.postSNRDB = postSNRDB
        self.noiseDropDB = noiseDropDB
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
    public var prompt: String?
    public var terms: [Term]?

    public init(
        preset: String? = nil,
        endpoint: String? = nil,
        model: String? = nil,
        key: String? = nil,
        appID: String? = nil,
        language: String? = nil,
        prompt: String? = nil,
        terms: [Term]? = nil
    ) {
        self.preset = preset
        self.endpoint = endpoint
        self.model = model
        self.key = key
        self.appID = appID
        self.language = language
        self.prompt = prompt
        self.terms = terms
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

    public init(bytesSent: Int, partial: String? = nil) {
        self.bytesSent = bytesSent
        self.partial = partial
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
