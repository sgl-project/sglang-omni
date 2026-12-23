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
    public var systemOverride: String?
    public var omitTrailingPeriod: Bool?
    public var chineseSpacing: String?

    public init(
        cleanup: Bool,
        structure: Bool? = nil,
        prompt: String? = nil,
        systemOverride: String? = nil,
        omitTrailingPeriod: Bool? = nil,
        chineseSpacing: String? = nil
    ) {
        self.cleanup = cleanup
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

    public init(path: String, preset: String? = nil, endpoint: String? = nil, model: String? = nil,
                key: String? = nil, appID: String? = nil, language: String? = nil,
                languageHints: [String]? = nil, prompt: String? = nil,
                terms: [Term]? = nil) {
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

    public init(
        preset: String,
        endpoint: String? = nil,
        model: String? = nil,
        key: String? = nil,
        appID: String? = nil,
        recognitionPrompt: String? = nil
    ) {
        self.preset = preset
        self.endpoint = endpoint
        self.model = model
        self.key = key
        self.appID = appID
        self.recognitionPrompt = recognitionPrompt
    }
}

/// A remote speech service the settings offer.
public struct SpeechPreset: Codable, Equatable, Hashable, Identifiable, Sendable {
    public var id: String
    public var name: String
    public var transport: String?
    public var endpoint: String?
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

    public init(
        text: String,
        language: String? = nil,
        model: String? = nil,
        latencyMillis: Int = 0,
        audioReport: AudioCleanReport? = nil
    ) {
        self.text = text
        self.language = language
        self.model = model
        self.latencyMillis = latencyMillis
        self.audioReport = audioReport
    }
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

    public init(
        preset: String? = nil,
        endpoint: String? = nil,
        model: String? = nil,
        key: String? = nil,
        appID: String? = nil,
        language: String? = nil,
        languageHints: [String]? = nil,
        prompt: String? = nil,
        terms: [Term]? = nil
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

/// Request to run the shared Go noise-floor-adaptive audio front-end over 16 kHz mono PCM16.
public struct AudioCleanRequest: Codable, Equatable, Sendable {
    public var pcmBase64: String
    public var sampleRate: Int?

    public init(pcmBase64: String, sampleRate: Int? = Recording.sampleRate) {
        self.pcmBase64 = pcmBase64
        self.sampleRate = sampleRate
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
