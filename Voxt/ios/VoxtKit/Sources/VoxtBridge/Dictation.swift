import Foundation

// The keyboard and the app talk through the App Group's container: the
// keyboard writes a command, the app writes its state, and each posts a
// Darwin notification so that the other reads the file at once. A keyboard
// extension cannot record, so the app holds the microphone in the
// background and runs the session; the keyboard only asks and types.

/// What the keyboard does with speech (VoxtKit's Feature of the same names).
public enum DictationFeature: String, Codable, Sendable {
    case transcribe
    case translate
}

/// What the keyboard asks the app.
public struct DictationCommand: Codable, Equatable, Sendable {
    public enum Action: String, Codable, Sendable {
        /// Start recording (the button pressed).
        case start
        /// Stop recording and run the rest of the session for feature (the
        /// tap that finishes; the feature was chosen when the finger slid).
        case stop
        /// Cancel the recording or the answer in progress.
        case cancel
        /// Runs the kept take again (take).
        case retry
        /// Deletes the kept take (take).
        case discard
        /// Stop in-flight LLM cleanup and deliver the raw ASR transcript immediately.
        case useRaw
        /// Re-run LLM cleanup on the raw transcript of the last degraded result.
        case repolish
        /// Switch the active microphone route (nil inputID means Automatic / system default).
        case selectInput
    }

    /// Increases with every command, so that the app handles each once.
    public var id: Int
    public var action: Action
    /// For stop or cancel.
    public var feature: DictationFeature?
    /// For retry and discard.
    public var take: UUID?
    /// For start: past it the keyboard gave the press up, so the app does not record.
    public var deadline: Date?
    /// For selectInput: hardware port UID (or nil for Automatic).
    public var inputID: String?

    public init(id: Int, action: Action, feature: DictationFeature? = nil, take: UUID? = nil, deadline: Date? = nil, inputID: String? = nil) {
        self.id = id
        self.action = action
        self.feature = feature
        self.take = take
        self.deadline = deadline
        self.inputID = inputID
    }

    public func expired(at now: Date) -> Bool { deadline.map { $0 <= now } ?? false }
}

/// What the app tells the keyboard.
public struct DictationState: Codable, Equatable, Sendable {
    public enum Phase: String, Codable, Sendable {
        /// No session: the keyboard opens the app to start one.
        case off
        /// The app holds the microphone and waits for a command.
        case ready
        case recording
        /// Recognising the speech, then the language model's step.
        case processing
        /// result holds the answer to type.
        case done
        /// message says why.
        case failed
    }

    public var phase: Phase
    /// The feature the answer in progress, or the last one, is for.
    public var feature: DictationFeature
    /// The input's level while recording (0...1).
    public var level: Float
    /// The answer, for done.
    public var result: String
    /// Increases with every answer, so that the keyboard types each once.
    public var resultID: Int
    /// Why it failed, or a warning beside a result, in the app's language.
    public var message: String
    /// The last command the app handled.
    public var command: Int
    /// The app's heartbeat: past this the session is gone (the app was
    /// closed or the system stopped it).
    public var aliveUntil: Date
    /// The take the app kept on disk for the last failure or cancel; nil when it was not written.
    public var take: UUID?
    /// Live streaming partial transcript while recording/processing (optional, backwards-compatible).
    public var partial: String?
    /// Completed raw ASR transcript awaiting LLM cleanup (optional, backwards-compatible).
    public var rawSpeech: String?
    /// Active microphone display label while recording (e.g. "AirPods Pro", "iPhone Microphone").
    public var inputDevice: String?
    /// True while the Main App's own VoiceSession is actively recording/busy so the keyboard
    /// refuses competing WebKit `getUserMedia` capture.
    public var mainAppRecording: Bool
    /// Name of the active local model that is downloaded on disk but not yet compiled in the foreground.
    public var compileNeededModel: String?
    /// Configured background mic idle timeout in minutes (0 = after each use, 5 = default, 30 = extended).
    public var idleTimeoutMinutes: Int
    /// True strictly when the host released the microphone due to its idle timeout
    /// (as opposed to never started, manually closed, or suspended by iOS).
    public var closedByIdleTimeout: Bool
    /// True when the latest done result fell back to raw ASR because LLM polish failed.
    public var polishFailed: Bool
    /// Currently available hardware microphone inputs reported by the host session.
    public var availableInputs: [AudioInputOption]
    /// Explicitly chosen microphone port UID, or nil when Automatic.
    public var preferredInputID: String?

    public init(phase: Phase, feature: DictationFeature = .transcribe, level: Float = 0, result: String = "", resultID: Int = 0,
                message: String = "", command: Int = 0, aliveUntil: Date = .distantPast, take: UUID? = nil, partial: String? = nil,
                rawSpeech: String? = nil, inputDevice: String? = nil, mainAppRecording: Bool = false, compileNeededModel: String? = nil,
                idleTimeoutMinutes: Int = 5, closedByIdleTimeout: Bool = false, polishFailed: Bool = false,
                availableInputs: [AudioInputOption] = [], preferredInputID: String? = nil) {
        self.phase = phase
        self.feature = feature
        self.level = level
        self.result = result
        self.resultID = resultID
        self.message = message
        self.command = command
        self.aliveUntil = aliveUntil
        self.take = take
        self.partial = partial
        self.rawSpeech = rawSpeech
        self.inputDevice = inputDevice
        self.mainAppRecording = mainAppRecording
        self.compileNeededModel = compileNeededModel
        self.idleTimeoutMinutes = idleTimeoutMinutes
        self.closedByIdleTimeout = closedByIdleTimeout
        self.polishFailed = polishFailed
        self.availableInputs = availableInputs
        self.preferredInputID = preferredInputID
    }

    private enum CodingKeys: String, CodingKey {
        case phase, feature, level, result, resultID, message, command, aliveUntil, take, partial, rawSpeech, inputDevice, mainAppRecording, compileNeededModel, idleTimeoutMinutes, closedByIdleTimeout, polishFailed, availableInputs, preferredInputID
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        phase = try c.decode(Phase.self, forKey: .phase)
        feature = try c.decode(DictationFeature.self, forKey: .feature)
        level = try c.decode(Float.self, forKey: .level)
        result = try c.decode(String.self, forKey: .result)
        resultID = try c.decode(Int.self, forKey: .resultID)
        message = try c.decode(String.self, forKey: .message)
        command = try c.decode(Int.self, forKey: .command)
        aliveUntil = try c.decode(Date.self, forKey: .aliveUntil)
        take = try c.decodeIfPresent(UUID.self, forKey: .take)
        partial = try c.decodeIfPresent(String.self, forKey: .partial)
        rawSpeech = try c.decodeIfPresent(String.self, forKey: .rawSpeech)
        inputDevice = try c.decodeIfPresent(String.self, forKey: .inputDevice)
        mainAppRecording = try c.decodeIfPresent(Bool.self, forKey: .mainAppRecording) ?? false
        compileNeededModel = try c.decodeIfPresent(String.self, forKey: .compileNeededModel)
        idleTimeoutMinutes = try c.decodeIfPresent(Int.self, forKey: .idleTimeoutMinutes) ?? 5
        closedByIdleTimeout = try c.decodeIfPresent(Bool.self, forKey: .closedByIdleTimeout) ?? false
        polishFailed = try c.decodeIfPresent(Bool.self, forKey: .polishFailed) ?? false
        availableInputs = try c.decodeIfPresent([AudioInputOption].self, forKey: .availableInputs) ?? []
        preferredInputID = try c.decodeIfPresent(String.self, forKey: .preferredInputID)
    }

    /// Whether the app is there to answer a command at now.
    public func isAlive(at now: Date) -> Bool {
        phase != .off && aliveUntil > now
    }
}

/// A selectable microphone input port shared between Main App (AVAudioSession)
/// and Keyboard Extension (WebKit / App Group).
public struct AudioInputOption: Codable, Equatable, Identifiable, Sendable {
    public var id: String
    public var name: String
    public var portType: String
    public var isBuiltIn: Bool

    public init(id: String, name: String, portType: String, isBuiltIn: Bool) {
        self.id = id
        self.name = name
        self.portType = portType
        self.isBuiltIn = isBuiltIn
    }

    /// Merges WebKit-enumerated audio inputs with `AVAudioSession.availableInputs` using
    /// stable identifiers so `AudioInputRoutePreferences` persists across keyboard reloads
    /// even when WebKit regenerates ephemeral `deviceId` values.
    public static func mergeWebKitDevices(
        _ webKit: [WebKitAudioDeviceSnapshot],
        sessionPorts: [AudioInputOption]
    ) -> [AudioInputOption] {
        var merged: [AudioInputOption] = []
        var seenIDs = Set<String>()
        var seenLowerNames = Set<String>()

        func appendUnique(_ option: AudioInputOption) {
            let trimmedName = option.name.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmedName.isEmpty else { return }
            let lower = trimmedName.lowercased()
            if seenIDs.contains(option.id) || seenLowerNames.contains(lower) {
                return
            }
            seenIDs.insert(option.id)
            seenLowerNames.insert(lower)
            merged.append(AudioInputOption(
                id: option.id,
                name: trimmedName,
                portType: option.portType,
                isBuiltIn: option.isBuiltIn
            ))
        }

        for port in sessionPorts {
            appendUnique(port)
        }

        for dev in webKit {
            let trimmedLabel = dev.label.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmedLabel.isEmpty else { continue }
            let lower = trimmedLabel.lowercased()
            if seenLowerNames.contains(lower) {
                continue
            }
            if dev.isBuiltIn, let existingBuiltIn = merged.first(where: { $0.isBuiltIn }) {
                _ = existingBuiltIn
                continue
            }
            if let matchingPort = sessionPorts.first(where: {
                $0.name.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() == lower
                    || (dev.isBuiltIn && $0.isBuiltIn)
            }) {
                appendUnique(matchingPort)
                continue
            }
            let stableID = dev.isBuiltIn ? "webkit-builtin-mic" : "webkit-ext:\(lower)"
            let portType = dev.isBuiltIn ? "MicrophoneBuiltIn" : "WebKitExternalAudio"
            appendUnique(AudioInputOption(
                id: stableID,
                name: trimmedLabel,
                portType: portType,
                isBuiltIn: dev.isBuiltIn
            ))
        }

        return merged
    }
}

/// Lightweight device snapshot returned by WebKit `navigator.mediaDevices.enumerateDevices()`.
public struct WebKitAudioDeviceSnapshot: Equatable, Sendable {
    public let id: String
    public let label: String
    public let isBuiltIn: Bool

    public init(id: String, label: String, isBuiltIn: Bool) {
        self.id = id
        self.label = label
        self.isBuiltIn = isBuiltIn
    }
}

/// Persisted user preference for microphone input selection (`nil` file / uid means Automatic).
public struct PreferredAudioInput: Codable, Equatable, Sendable {
    public var uid: String?
    public var name: String?
    public var isBuiltIn: Bool

    public init(uid: String?, name: String?, isBuiltIn: Bool) {
        self.uid = uid
        self.name = name
        self.isBuiltIn = isBuiltIn
    }
}

/// Strategy A: context-scoped microphone preferences keyed by the sorted set of connected
/// external input IDs (e.g. overriding `Tesla Model 3` -> `iPhone Microphone` without
/// locking out `AirPods Pro` when the user leaves the car).
public struct AudioInputRoutePreferences: Codable, Equatable, Sendable {
    public static let maxEntries = 32
    public var overrides: [String: PreferredAudioInput]
    public var order: [String]

    public init(overrides: [String: PreferredAudioInput] = [:], order: [String] = []) {
        self.overrides = overrides
        self.order = order
    }

    public static func contextKey(for inputs: [AudioInputOption]) -> String? {
        let externals = inputs
            .filter { !$0.isBuiltIn }
            .map { $0.id.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        guard !externals.isEmpty else { return nil }
        return Set(externals).sorted().joined(separator: "|")
    }

    public func resolve(for inputs: [AudioInputOption]) -> PreferredAudioInput? {
        guard let key = Self.contextKey(for: inputs),
              let pref = overrides[key],
              let uid = pref.uid else {
            return nil
        }
        guard inputs.contains(where: { $0.id == uid || (pref.isBuiltIn && $0.isBuiltIn) }) else {
            return nil
        }
        return pref
    }

    public mutating func set(_ pref: PreferredAudioInput?, for inputs: [AudioInputOption]) {
        guard let key = Self.contextKey(for: inputs) else { return }
        if let pref, pref.uid != nil {
            overrides[key] = pref
            order.removeAll(where: { $0 == key })
            order.append(key)
            while order.count > Self.maxEntries {
                let evicted = order.removeFirst()
                overrides.removeValue(forKey: evicted)
            }
        } else {
            overrides.removeValue(forKey: key)
            order.removeAll(where: { $0 == key })
        }
    }
}

/// Formats active microphone route labels into a compact icon + short name for the
/// recording status indicator across both Keyboard and Voice screens.
public enum AudioInputDisplay {
    public static func symbolName(for rawLabel: String) -> String {
        let lower = rawLabel.lowercased()
        if lower.contains("airpods max") {
            return "airpodsmax"
        }
        if lower.contains("airpods pro") {
            return "airpodspro"
        }
        if lower.contains("airpods") {
            return "airpods"
        }
        if lower.contains("headphone") || lower.contains("headset") || lower.contains("earpod") || lower.contains("buds") || lower.contains("bluetooth") || lower.contains("beats") || lower.contains("耳机") {
            return "headphones"
        }
        if lower.contains("iphone") {
            return "iphone"
        }
        if lower.contains("ipad") {
            return "ipad"
        }
        return "mic.fill"
    }

    public static func shortLabel(for rawLabel: String) -> String {
        let trimmed = rawLabel.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return "" }
        let lower = trimmed.lowercased()
        if lower == "iphone microphone" || lower == "iphone 麦克风" || lower == "built-in microphone" {
            return "iPhone"
        }
        if lower == "ipad microphone" || lower == "ipad 麦克风" {
            return "iPad"
        }
        // Strip possessive prefixes like "Alex's AirPods Pro" or "小王的 AirPods" for a crisp badge.
        if let range = trimmed.range(of: "AirPods", options: .caseInsensitive) {
            let suffix = String(trimmed[range.lowerBound...]).trimmingCharacters(in: .whitespacesAndNewlines)
            if !suffix.isEmpty {
                return String(suffix.prefix(16))
            }
        }
        return trimmed.count > 16 ? String(trimmed.prefix(15)) + "…" : trimmed
    }
}

/// Structured speech-biasing context compiled by Go's `speech.plan` RPC (e.g. Soniox `context.terms` + `context.text`).
public struct ASRContext: Codable, Equatable, Sendable {
    public var terms: [String]?
    public var text: String?

    public init(terms: [String]? = nil, text: String? = nil) {
        self.terms = terms
        self.text = text
    }
}

/// Typed JSON primitive value for `ResolvedASRPlan.asrOptions` (`map[string]any` in Go `plan.go`).
public enum ASROptionValue: Codable, Equatable, Sendable {
    case bool(Bool)
    case int(Int)
    case double(Double)
    case string(String)

    public init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if let b = try? container.decode(Bool.self) {
            self = .bool(b)
        } else if let i = try? container.decode(Int.self) {
            self = .int(i)
        } else if let d = try? container.decode(Double.self) {
            self = .double(d)
        } else if let s = try? container.decode(String.self) {
            self = .string(s)
        } else {
            throw DecodingError.dataCorruptedError(in: container, debugDescription: "Unsupported ASROptionValue JSON primitive")
        }
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        switch self {
        case .bool(let b): try container.encode(b)
        case .int(let i): try container.encode(i)
        case .double(let d): try container.encode(d)
        case .string(let s): try container.encode(s)
        }
    }

    /// Bridges to Foundation JSONSerialization-compatible value.
    public var anyValue: Any {
        switch self {
        case .bool(let b): return b
        case .int(let i): return i
        case .double(let d): return d
        case .string(let s): return s
        }
    }
}

/// Deterministic, secret-free wire execution plan compiled by Go `voxtcore.ResolveASRPlan` (`speech.plan` RPC)
/// so the zero-Go iOS Keyboard Extension executes the exact same endpoints, headers, form fields, codecs,
/// silence filters, and post-processing regexes as desktop/Route-A Go.
public struct ResolvedASRPlan: Codable, Equatable, Sendable {
    public var preset: String
    public var model: String
    public var asyncModel: String?
    public var transport: String
    public var stream: Bool
    public var responseStream: Bool
    public var supportedTransports: [String]?
    public var resolvedTransport: String?
    public var endpoint: String
    public var restBaseURL: String?
    public var realtimeURL: String?
    public var headers: [String: String]?
    public var formFields: [String: String]?
    public var basic: Bool
    public var languageHeader: String?
    public var languageHints: [String]?
    public var prompt: String?
    public var context: ASRContext?
    public var asrOptions: [String: ASROptionValue]?
    public var postStripRegex: String?
    public var silenceSubstrings: [String]?
    public var supportsContext: Bool
    public var batchCodec: String
    public var maxPromptBytes: Int?
    public var keyOptional: Bool

    /// Convenience alias matching Go's `Basic` multipart mode (e.g. Zhipu GLM-ASR omits `response_format`/`language`).
    public var basicMultipart: Bool {
        get { basic }
        set { basic = newValue }
    }

    public init(
        preset: String,
        model: String,
        asyncModel: String? = nil,
        transport: String,
        stream: Bool,
        responseStream: Bool = false,
        supportedTransports: [String]? = nil,
        resolvedTransport: String? = nil,
        endpoint: String,
        restBaseURL: String? = nil,
        realtimeURL: String? = nil,
        headers: [String: String]? = nil,
        formFields: [String: String]? = nil,
        basic: Bool = false,
        languageHeader: String? = nil,
        languageHints: [String]? = nil,
        prompt: String? = nil,
        context: ASRContext? = nil,
        asrOptions: [String: ASROptionValue]? = nil,
        postStripRegex: String? = nil,
        silenceSubstrings: [String]? = nil,
        supportsContext: Bool = false,
        batchCodec: String = "wav",
        maxPromptBytes: Int? = nil,
        keyOptional: Bool = false
    ) {
        self.preset = preset
        self.model = model
        self.asyncModel = asyncModel
        self.transport = transport
        self.stream = stream
        self.responseStream = responseStream
        self.supportedTransports = supportedTransports
        self.resolvedTransport = resolvedTransport
        self.endpoint = endpoint
        self.restBaseURL = restBaseURL
        self.realtimeURL = realtimeURL
        self.headers = headers
        self.formFields = formFields
        self.basic = basic
        self.languageHeader = languageHeader
        self.languageHints = languageHints
        self.prompt = prompt
        self.context = context
        self.asrOptions = asrOptions
        self.postStripRegex = postStripRegex
        self.silenceSubstrings = silenceSubstrings
        self.supportsContext = supportsContext
        self.batchCodec = batchCodec
        self.maxPromptBytes = maxPromptBytes
        self.keyOptional = keyOptional
    }

    private enum CodingKeys: String, CodingKey {
        case preset, model, asyncModel, transport, stream, responseStream, supportedTransports, resolvedTransport, endpoint
        case restBaseURL, realtimeURL, headers, formFields, basic
        case languageHeader, languageHints, prompt, context, asrOptions
        case postStripRegex, silenceSubstrings, supportsContext, batchCodec
        case maxPromptBytes, keyOptional
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        preset = try c.decode(String.self, forKey: .preset)
        model = try c.decode(String.self, forKey: .model)
        asyncModel = try c.decodeIfPresent(String.self, forKey: .asyncModel)
        transport = try c.decode(String.self, forKey: .transport)
        stream = try c.decodeIfPresent(Bool.self, forKey: .stream) ?? false
        responseStream = try c.decodeIfPresent(Bool.self, forKey: .responseStream) ?? false
        supportedTransports = try c.decodeIfPresent([String].self, forKey: .supportedTransports)
        resolvedTransport = try c.decodeIfPresent(String.self, forKey: .resolvedTransport)
        endpoint = try c.decode(String.self, forKey: .endpoint)
        restBaseURL = try c.decodeIfPresent(String.self, forKey: .restBaseURL)
        realtimeURL = try c.decodeIfPresent(String.self, forKey: .realtimeURL)
        headers = try c.decodeIfPresent([String: String].self, forKey: .headers)
        formFields = try c.decodeIfPresent([String: String].self, forKey: .formFields)
        basic = try c.decodeIfPresent(Bool.self, forKey: .basic) ?? false
        languageHeader = try c.decodeIfPresent(String.self, forKey: .languageHeader)
        languageHints = try c.decodeIfPresent([String].self, forKey: .languageHints)
        prompt = try c.decodeIfPresent(String.self, forKey: .prompt)
        context = try c.decodeIfPresent(ASRContext.self, forKey: .context)
        asrOptions = try c.decodeIfPresent([String: ASROptionValue].self, forKey: .asrOptions)
        postStripRegex = try c.decodeIfPresent(String.self, forKey: .postStripRegex)
        silenceSubstrings = try c.decodeIfPresent([String].self, forKey: .silenceSubstrings)
        supportsContext = try c.decodeIfPresent(Bool.self, forKey: .supportsContext) ?? false
        batchCodec = try c.decodeIfPresent(String.self, forKey: .batchCodec) ?? "wav"
        maxPromptBytes = try c.decodeIfPresent(Int.self, forKey: .maxPromptBytes)
        keyOptional = try c.decodeIfPresent(Bool.self, forKey: .keyOptional) ?? false
    }

    /// Expands `${API_KEY}` placeholders in plan headers using the Keychain secret at request time.
    /// Headers that require `${API_KEY}` are omitted when `apiKey` is empty.
    public func resolvedHeaders(apiKey: String) -> [String: String] {
        guard let headers else { return [:] }
        var out: [String: String] = [:]
        for (name, rawValue) in headers {
            if rawValue.contains("${API_KEY}") {
                guard !apiKey.isEmpty else { continue }
                out[name] = rawValue.replacingOccurrences(of: "${API_KEY}", with: apiKey)
            } else {
                out[name] = rawValue
            }
        }
        return out
    }
}

/// Request sent to Go `llm.plan` RPC to compile a secret-free execution plan
/// for any language model preset so zero-Go clients (Keyboard Extension) never
/// branch on provider IDs.
public struct LLMPlanRequest: Codable, Equatable, Sendable {
    public var preset: String
    public var baseURL: String?
    public var model: String?
    public var api: String?

    public init(preset: String, baseURL: String? = nil, model: String? = nil, api: String? = nil) {
        self.preset = preset
        self.baseURL = baseURL
        self.model = model
        self.api = api
    }
}

/// Declarative OAuth2 refresh-token exchange contract used by `LLMAuthPlan`
/// when `kind == "oauth_refresh"`.
public struct LLMOAuthRefreshPlan: Codable, Equatable, Sendable {
    public var tokenEndpoint: String
    public var clientID: String
    public var contentType: String
    public var refreshField: String
    public var accountField: String?
    public var emailField: String?
    public var accountHeader: String?
    public var clientIDField: String?
    public var tokenEndpointField: String?
    public var resourceField: String?
    public var modeField: String?

    public init(
        tokenEndpoint: String,
        clientID: String,
        contentType: String = "application/json",
        refreshField: String = "r",
        accountField: String? = "a",
        emailField: String? = "e",
        accountHeader: String? = nil,
        clientIDField: String? = nil,
        tokenEndpointField: String? = nil,
        resourceField: String? = nil,
        modeField: String? = nil
    ) {
        self.tokenEndpoint = tokenEndpoint
        self.clientID = clientID
        self.contentType = contentType
        self.refreshField = refreshField
        self.accountField = accountField
        self.emailField = emailField
        self.accountHeader = accountHeader
        self.clientIDField = clientIDField
        self.tokenEndpointField = tokenEndpointField
        self.resourceField = resourceField
        self.modeField = modeField
    }
}

/// Declarative credential attachment strategy for `ResolvedLLMPlan`.
public struct LLMAuthPlan: Codable, Equatable, Sendable {
    /// `"bearer"`, `"header"`, `"oauth_refresh"`, or `"none"`.
    public var kind: String
    public var headerName: String?
    public var oauth: LLMOAuthRefreshPlan?

    public init(kind: String, headerName: String? = nil, oauth: LLMOAuthRefreshPlan? = nil) {
        self.kind = kind
        self.headerName = headerName
        self.oauth = oauth
    }
}

/// Deterministic, secret-free wire plan compiled by Go `llm.plan` from
/// `internal/llm/presets.json`. Executed generically by `UniversalLLMExecutor`
/// with zero provider-ID conditionals.
public struct ResolvedLLMPlan: Codable, Equatable, Sendable {
    public var preset: String
    public var model: String
    /// `"chat_completions"`, `"responses"`, or `"anthropic_messages"`.
    public var wireAPI: String
    public var endpoint: String
    public var auth: LLMAuthPlan
    public var headers: [String: String]?
    public var extraBodyJSON: String?
    public var maxTokensField: String?
    public var bareBody: Bool
    public var streamRequired: Bool
    public var supportsPredictedOutputs: Bool
    public var keyOptional: Bool
    public var skipPrewarm: Bool

    public init(
        preset: String,
        model: String,
        wireAPI: String,
        endpoint: String,
        auth: LLMAuthPlan,
        headers: [String: String]? = nil,
        extraBodyJSON: String? = nil,
        maxTokensField: String? = nil,
        bareBody: Bool = false,
        streamRequired: Bool = false,
        supportsPredictedOutputs: Bool = false,
        keyOptional: Bool = false,
        skipPrewarm: Bool = false
    ) {
        self.preset = preset
        self.model = model
        self.wireAPI = wireAPI
        self.endpoint = endpoint
        self.auth = auth
        self.headers = headers
        self.extraBodyJSON = extraBodyJSON
        self.maxTokensField = maxTokensField
        self.bareBody = bareBody
        self.streamRequired = streamRequired
        self.supportsPredictedOutputs = supportsPredictedOutputs
        self.keyOptional = keyOptional
        self.skipPrewarm = skipPrewarm
    }

    private enum CodingKeys: String, CodingKey {
        case preset, model, wireAPI, endpoint, auth, headers, extraBodyJSON
        case maxTokensField, bareBody, streamRequired, supportsPredictedOutputs
        case keyOptional, skipPrewarm
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        preset = try c.decode(String.self, forKey: .preset)
        model = try c.decode(String.self, forKey: .model)
        wireAPI = try c.decode(String.self, forKey: .wireAPI)
        endpoint = try c.decode(String.self, forKey: .endpoint)
        auth = try c.decode(LLMAuthPlan.self, forKey: .auth)
        headers = try c.decodeIfPresent([String: String].self, forKey: .headers)
        extraBodyJSON = try c.decodeIfPresent(String.self, forKey: .extraBodyJSON)
        maxTokensField = try c.decodeIfPresent(String.self, forKey: .maxTokensField)
        bareBody = try c.decodeIfPresent(Bool.self, forKey: .bareBody) ?? false
        streamRequired = try c.decodeIfPresent(Bool.self, forKey: .streamRequired) ?? false
        supportsPredictedOutputs = try c.decodeIfPresent(Bool.self, forKey: .supportsPredictedOutputs) ?? false
        keyOptional = try c.decodeIfPresent(Bool.self, forKey: .keyOptional) ?? false
        skipPrewarm = try c.decodeIfPresent(Bool.self, forKey: .skipPrewarm) ?? false
    }
}

/// Non-secret runtime snapshot synced from the app to the keyboard extension
/// only when the Developer Option "Experimental in-keyboard mic (WebKit)" is
/// enabled. API keys stay strictly in the shared Keychain and are never written here.
/// Standard per-provider speech transport preference owned by Go `internal/providers`.
public enum SpeechTransport: String, Codable, CaseIterable, Equatable, Sendable {
    case automatic = ""
    case websocket = "websocket"
    case sse = "sse"
    case batch = "batch"

    public init(from decoder: Decoder) throws {
        let raw = (try decoder.singleValueContainer().decode(String.self)).trimmingCharacters(in: .whitespacesAndNewlines)
        self = Self.normalized(raw)
    }

    public static func normalized(_ raw: String) -> SpeechTransport {
        switch raw.trimmingCharacters(in: .whitespacesAndNewlines) {
        case "", "automatic": return .automatic
        case "websocket", "realtimeWebSocket": return .websocket
        case "sse", "httpStream": return .sse
        case "batch", "httpBatch": return .batch
        default: return .automatic
        }
    }

    /// Non-empty wire value for Go RPCs (`nil` for `.automatic`).
    public var wireValue: String? {
        self == .automatic ? nil : rawValue
    }
}

public struct ExperimentalKeyboardMicConfig: Codable, Equatable, Sendable {
    public var enabled: Bool
    public var speechEngine: String
    public var speechPreset: String
    public var speechEndpoint: String
    public var speechModel: String
    public var speechKeyAccount: String
    public var speechKeyOptional: Bool
    public var speechLanguage: String?
    public var llmPreset: String
    public var llmBaseURL: String
    public var llmModel: String
    public var llmKeyAccount: String
    public var llmKeyOptional: Bool
    public var transcribeCleanup: Bool
    public var transcribeStructure: Bool
    public var transcribePrompt: String
    public var transcribeOmitTrailingPeriod: Bool
    public var transcribeChineseSpacing: String
    public var translateCleanup: Bool
    public var translateTargetLanguage: String
    public var translatePrompt: String
    public var mainLanguage: String
    public var otherLanguages: [String]
    public var dictionaryTerms: [String]
    public var dictionaryAliases: [DictionaryAliasEntry]
    public var dictionaryNotes: String
    public var liveStreamingEnabled: Bool
    public var speechTransport: SpeechTransport
    public var speculativeHeadStartEnabled: Bool
    public var predictedOutputsEnabled: Bool
    public var archiveAudio: Bool
    public var includeDiagnosticsText: Bool
    /// Pre-rendered Go `internal/compose` system prompts synced from the main app so the
    /// lightweight keyboard extension runs 100% identical desktop/Route-A prompts with 0 MB Go overhead.
    public var transcribeSystemPromptZH: String
    public var transcribeSystemPromptEN: String
    public var translateSystemPromptZH: String
    public var translateSystemPromptEN: String
    /// Optional secret-free ASR wire plan compiled by Go `speech.plan` RPC (100% backward-compatible).
    public var asrPlan: ResolvedASRPlan?
    /// Optional secret-free LLM wire plan compiled by Go `llm.plan` RPC (100% backward-compatible).
    public var llmPlan: ResolvedLLMPlan?

    public init(
        enabled: Bool = false,
        speechEngine: String = "onDevice",
        speechPreset: String = "",
        speechEndpoint: String = "",
        speechModel: String = "",
        speechKeyAccount: String = "",
        speechKeyOptional: Bool = false,
        speechLanguage: String? = nil,
        llmPreset: String = "",
        llmBaseURL: String = "",
        llmModel: String = "",
        llmKeyAccount: String = "",
        llmKeyOptional: Bool = false,
        transcribeCleanup: Bool = true,
        transcribeStructure: Bool = true,
        transcribePrompt: String = "",
        transcribeOmitTrailingPeriod: Bool = false,
        transcribeChineseSpacing: String = "latin",
        translateCleanup: Bool = true,
        translateTargetLanguage: String = "en",
        translatePrompt: String = "",
        mainLanguage: String = "en",
        otherLanguages: [String] = [],
        dictionaryTerms: [String] = [],
        dictionaryAliases: [DictionaryAliasEntry] = [],
        dictionaryNotes: String = "",
        liveStreamingEnabled: Bool = true,
        speechTransport: SpeechTransport = .automatic,
        speculativeHeadStartEnabled: Bool = true,
        predictedOutputsEnabled: Bool = true,
        archiveAudio: Bool = true,
        includeDiagnosticsText: Bool = false,
        transcribeSystemPromptZH: String = "",
        transcribeSystemPromptEN: String = "",
        translateSystemPromptZH: String = "",
        translateSystemPromptEN: String = "",
        asrPlan: ResolvedASRPlan? = nil,
        llmPlan: ResolvedLLMPlan? = nil
    ) {
        self.enabled = enabled
        self.speechEngine = speechEngine
        self.speechPreset = speechPreset
        self.speechEndpoint = speechEndpoint
        self.speechModel = speechModel
        self.speechKeyAccount = speechKeyAccount
        self.speechKeyOptional = speechKeyOptional
        self.speechLanguage = speechLanguage
        self.llmPreset = llmPreset
        self.llmBaseURL = llmBaseURL
        self.llmModel = llmModel
        self.llmKeyAccount = llmKeyAccount
        self.llmKeyOptional = llmKeyOptional
        self.transcribeCleanup = transcribeCleanup
        self.transcribeStructure = transcribeStructure
        self.transcribePrompt = transcribePrompt
        self.transcribeOmitTrailingPeriod = transcribeOmitTrailingPeriod
        self.transcribeChineseSpacing = transcribeChineseSpacing
        self.translateCleanup = translateCleanup
        self.translateTargetLanguage = translateTargetLanguage
        self.translatePrompt = translatePrompt
        self.mainLanguage = mainLanguage
        self.otherLanguages = otherLanguages
        self.dictionaryTerms = dictionaryTerms
        self.dictionaryAliases = dictionaryAliases
        self.dictionaryNotes = dictionaryNotes
        self.liveStreamingEnabled = liveStreamingEnabled
        self.speechTransport = speechTransport
        self.speculativeHeadStartEnabled = speculativeHeadStartEnabled
        self.predictedOutputsEnabled = predictedOutputsEnabled
        self.archiveAudio = archiveAudio
        self.includeDiagnosticsText = includeDiagnosticsText
        self.transcribeSystemPromptZH = transcribeSystemPromptZH
        self.transcribeSystemPromptEN = transcribeSystemPromptEN
        self.translateSystemPromptZH = translateSystemPromptZH
        self.translateSystemPromptEN = translateSystemPromptEN
        self.asrPlan = asrPlan
        self.llmPlan = llmPlan
    }

    private enum CodingKeys: String, CodingKey {
        case enabled, speechEngine, speechPreset, speechEndpoint, speechModel
        case speechKeyAccount, speechKeyOptional, speechLanguage
        case llmPreset, llmBaseURL, llmModel, llmKeyAccount, llmKeyOptional
        case transcribeCleanup, transcribeStructure, transcribePrompt
        case transcribeOmitTrailingPeriod, transcribeChineseSpacing
        case translateCleanup, translateTargetLanguage, translatePrompt
        case mainLanguage, otherLanguages, dictionaryTerms, dictionaryAliases, dictionaryNotes
        case liveStreamingEnabled, speechTransport, speechTransportMode
        case speculativeHeadStartEnabled, predictedOutputsEnabled, archiveAudio, includeDiagnosticsText
        case transcribeSystemPromptZH, transcribeSystemPromptEN
        case translateSystemPromptZH, translateSystemPromptEN
        case asrPlan, llmPlan
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(enabled, forKey: .enabled)
        try c.encode(speechEngine, forKey: .speechEngine)
        try c.encode(speechPreset, forKey: .speechPreset)
        try c.encode(speechEndpoint, forKey: .speechEndpoint)
        try c.encode(speechModel, forKey: .speechModel)
        try c.encode(speechKeyAccount, forKey: .speechKeyAccount)
        try c.encode(speechKeyOptional, forKey: .speechKeyOptional)
        try c.encodeIfPresent(speechLanguage, forKey: .speechLanguage)
        try c.encode(llmPreset, forKey: .llmPreset)
        try c.encode(llmBaseURL, forKey: .llmBaseURL)
        try c.encode(llmModel, forKey: .llmModel)
        try c.encode(llmKeyAccount, forKey: .llmKeyAccount)
        try c.encode(llmKeyOptional, forKey: .llmKeyOptional)
        try c.encode(transcribeCleanup, forKey: .transcribeCleanup)
        try c.encode(transcribeStructure, forKey: .transcribeStructure)
        try c.encode(transcribePrompt, forKey: .transcribePrompt)
        try c.encode(transcribeOmitTrailingPeriod, forKey: .transcribeOmitTrailingPeriod)
        try c.encode(transcribeChineseSpacing, forKey: .transcribeChineseSpacing)
        try c.encode(translateCleanup, forKey: .translateCleanup)
        try c.encode(translateTargetLanguage, forKey: .translateTargetLanguage)
        try c.encode(translatePrompt, forKey: .translatePrompt)
        try c.encode(mainLanguage, forKey: .mainLanguage)
        try c.encode(otherLanguages, forKey: .otherLanguages)
        try c.encode(dictionaryTerms, forKey: .dictionaryTerms)
        try c.encode(dictionaryAliases, forKey: .dictionaryAliases)
        try c.encode(dictionaryNotes, forKey: .dictionaryNotes)
        try c.encode(liveStreamingEnabled, forKey: .liveStreamingEnabled)
        try c.encode(speechTransport, forKey: .speechTransport)
        try c.encode(speculativeHeadStartEnabled, forKey: .speculativeHeadStartEnabled)
        try c.encode(predictedOutputsEnabled, forKey: .predictedOutputsEnabled)
        try c.encode(archiveAudio, forKey: .archiveAudio)
        try c.encode(includeDiagnosticsText, forKey: .includeDiagnosticsText)
        try c.encode(transcribeSystemPromptZH, forKey: .transcribeSystemPromptZH)
        try c.encode(transcribeSystemPromptEN, forKey: .transcribeSystemPromptEN)
        try c.encode(translateSystemPromptZH, forKey: .translateSystemPromptZH)
        try c.encode(translateSystemPromptEN, forKey: .translateSystemPromptEN)
        try c.encodeIfPresent(asrPlan, forKey: .asrPlan)
        try c.encodeIfPresent(llmPlan, forKey: .llmPlan)
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        enabled = try c.decodeIfPresent(Bool.self, forKey: .enabled) ?? false
        speechEngine = try c.decodeIfPresent(String.self, forKey: .speechEngine) ?? "onDevice"
        speechPreset = try c.decodeIfPresent(String.self, forKey: .speechPreset) ?? ""
        speechEndpoint = try c.decodeIfPresent(String.self, forKey: .speechEndpoint) ?? ""
        speechModel = try c.decodeIfPresent(String.self, forKey: .speechModel) ?? ""
        speechKeyAccount = try c.decodeIfPresent(String.self, forKey: .speechKeyAccount) ?? ""
        speechKeyOptional = try c.decodeIfPresent(Bool.self, forKey: .speechKeyOptional) ?? false
        speechLanguage = try c.decodeIfPresent(String.self, forKey: .speechLanguage)
        llmPreset = try c.decodeIfPresent(String.self, forKey: .llmPreset) ?? ""
        llmBaseURL = try c.decodeIfPresent(String.self, forKey: .llmBaseURL) ?? ""
        llmModel = try c.decodeIfPresent(String.self, forKey: .llmModel) ?? ""
        llmKeyAccount = try c.decodeIfPresent(String.self, forKey: .llmKeyAccount) ?? ""
        llmKeyOptional = try c.decodeIfPresent(Bool.self, forKey: .llmKeyOptional) ?? false
        transcribeCleanup = try c.decodeIfPresent(Bool.self, forKey: .transcribeCleanup) ?? true
        transcribeStructure = try c.decodeIfPresent(Bool.self, forKey: .transcribeStructure) ?? true
        transcribePrompt = try c.decodeIfPresent(String.self, forKey: .transcribePrompt) ?? ""
        transcribeOmitTrailingPeriod = try c.decodeIfPresent(Bool.self, forKey: .transcribeOmitTrailingPeriod) ?? false
        transcribeChineseSpacing = try c.decodeIfPresent(String.self, forKey: .transcribeChineseSpacing) ?? "latin"
        translateCleanup = try c.decodeIfPresent(Bool.self, forKey: .translateCleanup) ?? true
        translateTargetLanguage = try c.decodeIfPresent(String.self, forKey: .translateTargetLanguage) ?? "en"
        translatePrompt = try c.decodeIfPresent(String.self, forKey: .translatePrompt) ?? ""
        mainLanguage = try c.decodeIfPresent(String.self, forKey: .mainLanguage) ?? "en"
        otherLanguages = try c.decodeIfPresent([String].self, forKey: .otherLanguages) ?? []
        dictionaryTerms = try c.decodeIfPresent([String].self, forKey: .dictionaryTerms) ?? []
        dictionaryAliases = try c.decodeIfPresent([DictionaryAliasEntry].self, forKey: .dictionaryAliases) ?? []
        dictionaryNotes = try c.decodeIfPresent(String.self, forKey: .dictionaryNotes) ?? ""
        liveStreamingEnabled = try c.decodeIfPresent(Bool.self, forKey: .liveStreamingEnabled) ?? true
        if let decoded = try c.decodeIfPresent(SpeechTransport.self, forKey: .speechTransport) {
            speechTransport = decoded
        } else if let legacy = try c.decodeIfPresent(SpeechTransport.self, forKey: .speechTransportMode) {
            speechTransport = legacy
        } else {
            speechTransport = .automatic
        }
        speculativeHeadStartEnabled = try c.decodeIfPresent(Bool.self, forKey: .speculativeHeadStartEnabled) ?? true
        predictedOutputsEnabled = try c.decodeIfPresent(Bool.self, forKey: .predictedOutputsEnabled) ?? true
        archiveAudio = try c.decodeIfPresent(Bool.self, forKey: .archiveAudio) ?? true
        includeDiagnosticsText = try c.decodeIfPresent(Bool.self, forKey: .includeDiagnosticsText) ?? false
        transcribeSystemPromptZH = try c.decodeIfPresent(String.self, forKey: .transcribeSystemPromptZH) ?? ""
        transcribeSystemPromptEN = try c.decodeIfPresent(String.self, forKey: .transcribeSystemPromptEN) ?? ""
        translateSystemPromptZH = try c.decodeIfPresent(String.self, forKey: .translateSystemPromptZH) ?? ""
        translateSystemPromptEN = try c.decodeIfPresent(String.self, forKey: .translateSystemPromptEN) ?? ""
        asrPlan = try c.decodeIfPresent(ResolvedASRPlan.self, forKey: .asrPlan)
        llmPlan = try c.decodeIfPresent(ResolvedLLMPlan.self, forKey: .llmPlan)
    }

    /// Ordered, deduplicated 2-letter ISO-639-1 language hints for multilingual-capable
    /// remote ASR services such as Soniox (which accepts `language_hints` + `language_hints_strict`
    /// and handles Cantonese/Mandarin varieties under `"zh"`).
    public var resolvedLanguageHints: [String] {
        var out: [String] = []
        var seen: Set<String> = []
        func add(_ raw: String?) {
            guard let raw else { return }
            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            guard !trimmed.isEmpty else { return }
            let base = trimmed.split(whereSeparator: { $0 == "-" || $0 == "_" }).first.map(String.init) ?? trimmed
            let normalized: String
            switch base {
            case "yue", "cmn", "wuu", "nan", "hak":
                normalized = "zh"
            default:
                normalized = base
            }
            guard normalized.count == 2, seen.insert(normalized).inserted else { return }
            out.append(normalized)
        }
        add(speechLanguage)
        add(mainLanguage)
        for other in otherLanguages {
            add(other)
        }
        return out
    }

    /// True when the toggle is ON and a remote transcription endpoint supported by
    /// in-keyboard capture is configured: OpenAI-compatible HTTP endpoints (with
    /// live Realtime WebSocket upgrade on OpenAI), Soniox real-time WebSocket ASR,
    /// or Alibaba Cloud / Qwen DashScope real-time WebSocket ASR.
    public var supportsStandaloneCapture: Bool {
        guard enabled, speechEngine == "remote" else { return false }
        let lowerPreset = (asrPlan?.preset ?? speechPreset).lowercased()
        if lowerPreset == "doubao" || lowerPreset == "gemini" {
            return false
        }
        let rawEndpoint = (asrPlan?.endpoint.isEmpty == false) ? (asrPlan?.endpoint ?? "") : speechEndpoint
        let trimmed = rawEndpoint.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if lowerPreset == "aliyun" || lowerPreset == "soniox" {
            return trimmed.isEmpty
                || trimmed.hasPrefix("wss://")
                || trimmed.hasPrefix("ws://")
                || trimmed.hasPrefix("https://")
                || trimmed.hasPrefix("http://")
        }
        return trimmed.hasPrefix("https://") || trimmed.hasPrefix("http://")
    }
}

public struct DictionaryAliasEntry: Codable, Equatable, Sendable {
    public var term: String
    public var aliases: [String]

    public init(term: String, aliases: [String]) {
        self.term = term
        self.aliases = aliases
    }
}

/// Word-boundary-safe, CJK-safe, single-pass idempotent dictionary alias replacer.
///
/// Prevents two classic failure modes of naive substring loops:
/// 1. Mid-word Latin corruption (`"ai"` -> `"AI"` never corrupts `"said"`, `"mail"`, `"detail"`, `"openai"`),
///    while still matching standalone Latin aliases, mixed CJK+Latin (`"用ai写代码"`), and CJK aliases (`"奥拉链接"`).
/// 2. Multi-pass double-chaining (`"alpha"` -> `"Beta"`, `"beta"` -> `"Gamma"` applies once in a single scan).
public enum DictionaryAliasReplacer {
    private static func isASCIIWordScalar(_ scalar: UnicodeScalar) -> Bool {
        let v = scalar.value
        return (0x30...0x39).contains(v)
            || (0x41...0x5A).contains(v)
            || (0x61...0x7A).contains(v)
            || v == 0x5F // '_'
    }

    public static func apply(_ text: String, entries: [DictionaryAliasEntry]) -> String {
        guard !entries.isEmpty, !text.isEmpty else { return text }

        // Deduplicate by lowercased alias (longest alias wins on overlapping spans).
        var aliasToTerm: [String: String] = [:]
        var uniqueAliases: [String] = []
        let rawPairs: [(alias: String, term: String)] = entries
            .flatMap { entry in
                let term = entry.term.trimmingCharacters(in: .whitespacesAndNewlines)
                return entry.aliases.map { (alias: $0.trimmingCharacters(in: .whitespacesAndNewlines), term: term) }
            }
            .filter { !$0.alias.isEmpty && !$0.term.isEmpty }
            .sorted { $0.alias.count > $1.alias.count }

        for pair in rawPairs {
            let key = pair.alias.lowercased()
            if aliasToTerm[key] == nil {
                aliasToTerm[key] = pair.term
                uniqueAliases.append(pair.alias)
            }
        }
        guard !uniqueAliases.isEmpty else { return text }

        let patterns: [String] = uniqueAliases.map { alias in
            let escaped = NSRegularExpression.escapedPattern(for: alias)
            let prefix = alias.unicodeScalars.first.map(isASCIIWordScalar) == true ? "(?<![A-Za-z0-9_])" : ""
            let suffix = alias.unicodeScalars.last.map(isASCIIWordScalar) == true ? "(?![A-Za-z0-9_])" : ""
            return "\(prefix)\(escaped)\(suffix)"
        }
        let combinedPattern = "(?:" + patterns.joined(separator: "|") + ")"
        guard let regex = try? NSRegularExpression(pattern: combinedPattern, options: [.caseInsensitive]) else {
            return text
        }

        let nsRange = NSRange(text.startIndex..<text.endIndex, in: text)
        let matches = regex.matches(in: text, options: [], range: nsRange)
        guard !matches.isEmpty else { return text }

        var output = ""
        output.reserveCapacity(text.count)
        var cursor = text.startIndex
        for match in matches {
            guard let swiftRange = Range(match.range, in: text) else { continue }
            if swiftRange.lowerBound > cursor {
                output.append(contentsOf: text[cursor..<swiftRange.lowerBound])
            }
            let matchedSlice = String(text[swiftRange])
            if let replacement = aliasToTerm[matchedSlice.lowercased()] {
                output.append(replacement)
            } else {
                output.append(matchedSlice)
            }
            cursor = swiftRange.upperBound
        }
        if cursor < text.endIndex {
            output.append(contentsOf: text[cursor..<text.endIndex])
        }
        return output
    }
}

/// Completed or failed in-keyboard dictation queued in the shared App Group so the main app
/// imports it into History (or Unsent/Failed takes for 1-tap Retry when `failedError` is set).
public struct PendingKeyboardHistoryItem: Codable, Equatable, Sendable {
    public var id: UUID
    public var date: Date
    public var feature: DictationFeature
    public var speech: String
    public var result: String
    public var warning: String
    public var seconds: Double
    public var audioFileName: String?
    /// Non-nil when transcription failed after audio was captured; imported as a failed Take for Retry.
    public var failedError: String?
    /// Measured 10th-percentile acoustic noise floor (dBFS), for real environment insights.
    public var noiseFloorDB: Double?
    /// Measured 90th-percentile speech level (dBFS), for real whisper/quiet-speech insights.
    public var speechLevelDB: Double?
    /// Optional per-run performance fields recorded by in-keyboard direct capture.
    public var totalMs: Int?
    public var dspMs: Int?
    public var asrMs: Int?
    public var llmMs: Int?
    public var speechProvider: String?
    public var llmProvider: String?
    public var speechModel: String?
    public var llmModel: String?
    public var errorCategory: String?
    public var memoryMode: String?
    public var batteryBeforePct: Int?
    public var batteryAfterPct: Int?
    public var batteryDeltaPct: Double?
    public var batteryCharging: Bool?
    public var residentMB: Double?
    public var peakResidentMB: Double?
    public var thermalState: String?
    public var energyMJ: Int?
    public var breakdown: PerformanceStageBreakdown?

    private enum CodingKeys: String, CodingKey {
        case id, date, feature, speech, result, warning, seconds, audioFileName, failedError
        case noiseFloorDB, speechLevelDB
        case totalMs, dspMs, asrMs, llmMs, speechProvider, llmProvider, speechModel, llmModel, errorCategory, memoryMode
        case batteryBeforePct, batteryAfterPct, batteryDeltaPct, batteryCharging
        case residentMB, peakResidentMB, thermalState, energyMJ
        case breakdown
    }

    public init(
        id: UUID = UUID(),
        date: Date = Date(),
        feature: DictationFeature,
        speech: String,
        result: String,
        warning: String = "",
        seconds: Double = 0,
        audioFileName: String? = nil,
        failedError: String? = nil,
        noiseFloorDB: Double? = nil,
        speechLevelDB: Double? = nil,
        totalMs: Int? = nil,
        dspMs: Int? = nil,
        asrMs: Int? = nil,
        llmMs: Int? = nil,
        speechProvider: String? = nil,
        llmProvider: String? = nil,
        speechModel: String? = nil,
        llmModel: String? = nil,
        errorCategory: String? = nil,
        memoryMode: String? = nil,
        batteryBeforePct: Int? = nil,
        batteryAfterPct: Int? = nil,
        batteryDeltaPct: Double? = nil,
        batteryCharging: Bool? = nil,
        residentMB: Double? = nil,
        peakResidentMB: Double? = nil,
        thermalState: String? = nil,
        energyMJ: Int? = nil,
        breakdown: PerformanceStageBreakdown? = nil
    ) {
        self.id = id
        self.date = date
        self.feature = feature
        self.speech = speech
        self.result = result
        self.warning = warning
        self.seconds = seconds
        self.audioFileName = audioFileName
        self.failedError = failedError
        self.noiseFloorDB = noiseFloorDB
        self.speechLevelDB = speechLevelDB
        self.totalMs = totalMs
        self.dspMs = dspMs
        self.asrMs = asrMs
        self.llmMs = llmMs
        self.speechProvider = speechProvider
        self.llmProvider = llmProvider
        self.speechModel = speechModel
        self.llmModel = llmModel
        self.errorCategory = errorCategory
        self.memoryMode = memoryMode
        self.batteryBeforePct = batteryBeforePct
        self.batteryAfterPct = batteryAfterPct
        self.batteryDeltaPct = batteryDeltaPct
        self.batteryCharging = batteryCharging
        self.residentMB = residentMB
        self.peakResidentMB = peakResidentMB
        self.thermalState = thermalState
        self.energyMJ = energyMJ
        self.breakdown = breakdown
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decodeIfPresent(UUID.self, forKey: .id) ?? UUID()
        date = try c.decode(Date.self, forKey: .date)
        feature = try c.decode(DictationFeature.self, forKey: .feature)
        speech = try c.decode(String.self, forKey: .speech)
        result = try c.decode(String.self, forKey: .result)
        warning = try c.decodeIfPresent(String.self, forKey: .warning) ?? ""
        seconds = try c.decodeIfPresent(Double.self, forKey: .seconds) ?? 0
        audioFileName = try c.decodeIfPresent(String.self, forKey: .audioFileName)
        failedError = try c.decodeIfPresent(String.self, forKey: .failedError)
        noiseFloorDB = try c.decodeIfPresent(Double.self, forKey: .noiseFloorDB)
        speechLevelDB = try c.decodeIfPresent(Double.self, forKey: .speechLevelDB)
        totalMs = try c.decodeIfPresent(Int.self, forKey: .totalMs)
        dspMs = try c.decodeIfPresent(Int.self, forKey: .dspMs)
        asrMs = try c.decodeIfPresent(Int.self, forKey: .asrMs)
        llmMs = try c.decodeIfPresent(Int.self, forKey: .llmMs)
        speechProvider = try c.decodeIfPresent(String.self, forKey: .speechProvider)
        llmProvider = try c.decodeIfPresent(String.self, forKey: .llmProvider)
        speechModel = try c.decodeIfPresent(String.self, forKey: .speechModel)
        llmModel = try c.decodeIfPresent(String.self, forKey: .llmModel)
        errorCategory = try c.decodeIfPresent(String.self, forKey: .errorCategory)
        memoryMode = try c.decodeIfPresent(String.self, forKey: .memoryMode)
        batteryBeforePct = try c.decodeIfPresent(Int.self, forKey: .batteryBeforePct)
        batteryAfterPct = try c.decodeIfPresent(Int.self, forKey: .batteryAfterPct)
        batteryDeltaPct = try c.decodeIfPresent(Double.self, forKey: .batteryDeltaPct)
        batteryCharging = try c.decodeIfPresent(Bool.self, forKey: .batteryCharging)
        residentMB = try c.decodeIfPresent(Double.self, forKey: .residentMB)
        peakResidentMB = try c.decodeIfPresent(Double.self, forKey: .peakResidentMB)
        thermalState = try c.decodeIfPresent(String.self, forKey: .thermalState)
        energyMJ = try c.decodeIfPresent(Int.self, forKey: .energyMJ)
        breakdown = try c.decodeIfPresent(PerformanceStageBreakdown.self, forKey: .breakdown)
    }
}

/// Lightweight intent stored by the keyboard when the user taps Speak while the
/// container app session is offline, so returning to the keyboard starts recording immediately.
public struct PendingAutoRecord: Codable, Equatable, Sendable {
    public let feature: DictationFeature
    public let requestedAt: Date
    public let preferHostMic: Bool

    public init(feature: DictationFeature, requestedAt: Date = Date(), preferHostMic: Bool = false) {
        self.feature = feature
        self.requestedAt = requestedAt
        self.preferHostMic = preferHostMic
    }

    private enum CodingKeys: String, CodingKey {
        case feature, requestedAt, preferHostMic
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        feature = try c.decode(DictationFeature.self, forKey: .feature)
        requestedAt = try c.decode(Date.self, forKey: .requestedAt)
        preferHostMic = try c.decodeIfPresent(Bool.self, forKey: .preferHostMic) ?? false
    }
}

/// Persisted in-flight in-keyboard (Route B) processing state so reopening the keyboard
/// after a dismiss, screen lock, or extension reload immediately shows "Finishing previous…"
/// until the pipeline finishes or persists a pending result.
public struct InKeyboardProcessingState: Codable, Equatable, Sendable {
    public var feature: DictationFeature
    public var documentID: String?
    public var startedAt: Date
    public var rawSpeech: String
    /// Process ID that initiated this in-keyboard processing run.
    /// If a different keyboard extension PID reads it after a lock-screen restart,
    /// the original in-flight task is gone and the stale marker is auto-cleared.
    public var processID: Int32?

    public init(
        feature: DictationFeature,
        documentID: String? = nil,
        startedAt: Date = Date(),
        rawSpeech: String = "",
        processID: Int32? = ProcessInfo.processInfo.processIdentifier
    ) {
        self.feature = feature
        self.documentID = documentID
        self.startedAt = startedAt
        self.rawSpeech = rawSpeech
        self.processID = processID
    }
}

/// Persisted result from an in-keyboard dictation that completed while the keyboard
/// was dismissed, surviving keyboard extension reloads.
public struct PendingInKeyboardResult: Codable, Equatable, Sendable {
    public let text: String
    public let documentID: String?
    public let note: String?
    public let polishFailed: Bool
    public let createdAt: Date

    public init(
        text: String,
        documentID: String?,
        note: String? = nil,
        polishFailed: Bool = false,
        createdAt: Date = Date()
    ) {
        self.text = text
        self.documentID = documentID
        self.note = note
        self.polishFailed = polishFailed
        self.createdAt = createdAt
    }

    enum CodingKeys: String, CodingKey {
        case text, documentID, note, polishFailed, createdAt
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        text = try c.decode(String.self, forKey: .text)
        documentID = try c.decodeIfPresent(String.self, forKey: .documentID)
        note = try c.decodeIfPresent(String.self, forKey: .note)
        polishFailed = try c.decodeIfPresent(Bool.self, forKey: .polishFailed) ?? false
        createdAt = try c.decode(Date.self, forKey: .createdAt)
    }
}

/// Persisted metadata for a failed in-keyboard (Route B) dictation whose audio is
/// kept on disk so the keyboard's Retry button works directly in-keyboard even after
/// extension reloads, without forcing a jump back to the main app.
public struct RetryableInKeyboardTake: Codable, Equatable, Sendable {
    public let id: UUID
    public let feature: DictationFeature
    public let documentID: String?
    public let errorMessage: String
    public let liveTranscript: String
    public let createdAt: Date

    public init(
        id: UUID = UUID(),
        feature: DictationFeature,
        documentID: String? = nil,
        errorMessage: String,
        liveTranscript: String = "",
        createdAt: Date = Date()
    ) {
        self.id = id
        self.feature = feature
        self.documentID = documentID
        self.errorMessage = errorMessage
        self.liveTranscript = liveTranscript
        self.createdAt = createdAt
    }
}

/// Persisted metadata for an in-keyboard recording interrupted by keyboard dismiss,
/// allowing reopening the keyboard within the TTL to auto-resume seamlessly with the
/// pre-dismiss audio stitched in front.
public struct InterruptedInKeyboardRecording: Codable, Equatable, Sendable {
    public let feature: DictationFeature
    public let documentID: String?
    public let startedAt: Date
    public let interruptedAt: Date
    public let liveTranscript: String

    public init(
        feature: DictationFeature,
        documentID: String?,
        startedAt: Date,
        interruptedAt: Date = Date(),
        liveTranscript: String = ""
    ) {
        self.feature = feature
        self.documentID = documentID
        self.startedAt = startedAt
        self.interruptedAt = interruptedAt
        self.liveTranscript = liveTranscript
    }
}

/// Action sent from Dynamic Island / Lock Screen Live Activity buttons into the Main App.
public enum LiveActivityAction: String, Codable, Equatable, Sendable {
    case stop
    case cancel
    case togglePause
}

/// Persisted App Group command from the zero-Go Live Activity Widget Extension.
public struct LiveActivityCommand: Codable, Equatable, Sendable {
    public let id: Int
    public let action: LiveActivityAction
    public let createdAt: Date

    public init(id: Int, action: LiveActivityAction, createdAt: Date = Date()) {
        self.id = id
        self.action = action
        self.createdAt = createdAt
    }
}

/// The files and notifications between the keyboard and the app.
/// Private UI Lab switch selecting how the 248 pt keyboard renders live recording.
public enum UILabKeyboardRecordingUX: String, Codable, Equatable, Sendable, CaseIterable {
    case legacy
    case waveOrb
    case fullPad

    public init(from decoder: Decoder) throws {
        let raw = (try? decoder.singleValueContainer().decode(String.self)) ?? "fullPad"
        switch raw {
        case "legacy":
            self = .legacy
        case "waveOrb", "waveCapsule", "canvas", "ribbon", "liveCaptions":
            self = .waveOrb
        case "fullPad":
            self = .fullPad
        default:
            self = .fullPad
        }
    }
}

/// Private UI Lab switch comparing tactile press-down glass against native iOS 26 Liquid Glass.
public enum UILabKeyboardGlassStyle: String, Codable, Equatable, Sendable, CaseIterable {
    case tactile
    case liquidGlass
}

/// Private UI Lab switch retained for backwards Codable compatibility.
public enum UILabTranscriptPacing: String, Codable, Equatable, Sendable, CaseIterable {
    case instant
    case soft
}

/// Non-secret private UI Lab experiment switches shared across Main App and Keyboard Extension.
/// Defaults to `.classic` so standard builds and eval suites keep identical baseline behavior.
public struct UILabConfig: Codable, Equatable, Sendable {
    public var keyboardRecordingUX: UILabKeyboardRecordingUX
    public var glassStyle: UILabKeyboardGlassStyle
    public var transcriptPacing: UILabTranscriptPacing
    public var slowPolishSkipEnabled: Bool
    public var polishFailRepolishEnabled: Bool
    public var designFoundationV2: Bool

    public init(
        keyboardRecordingUX: UILabKeyboardRecordingUX = .fullPad,
        glassStyle: UILabKeyboardGlassStyle = .tactile,
        transcriptPacing: UILabTranscriptPacing = .instant,
        slowPolishSkipEnabled: Bool = false,
        polishFailRepolishEnabled: Bool = true,
        designFoundationV2: Bool = false
    ) {
        self.keyboardRecordingUX = keyboardRecordingUX
        self.glassStyle = glassStyle
        self.transcriptPacing = transcriptPacing
        self.slowPolishSkipEnabled = slowPolishSkipEnabled
        self.polishFailRepolishEnabled = polishFailRepolishEnabled
        self.designFoundationV2 = designFoundationV2
    }

    private enum CodingKeys: String, CodingKey {
        case keyboardRecordingUX
        case glassStyle
        case transcriptPacing
        case slowPolishSkipEnabled
        case polishFailRepolishEnabled
        case designFoundationV2
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.keyboardRecordingUX = try container.decodeIfPresent(UILabKeyboardRecordingUX.self, forKey: .keyboardRecordingUX) ?? .fullPad
        self.glassStyle = try container.decodeIfPresent(UILabKeyboardGlassStyle.self, forKey: .glassStyle) ?? .tactile
        self.transcriptPacing = try container.decodeIfPresent(UILabTranscriptPacing.self, forKey: .transcriptPacing) ?? .instant
        self.slowPolishSkipEnabled = try container.decodeIfPresent(Bool.self, forKey: .slowPolishSkipEnabled) ?? false
        self.polishFailRepolishEnabled = try container.decodeIfPresent(Bool.self, forKey: .polishFailRepolishEnabled) ?? true
        self.designFoundationV2 = try container.decodeIfPresent(Bool.self, forKey: .designFoundationV2) ?? false
    }

    public static let classic = UILabConfig()

    public static let dreamPreset = UILabConfig(
        keyboardRecordingUX: .fullPad,
        glassStyle: .tactile,
        transcriptPacing: .instant,
        slowPolishSkipEnabled: true,
        polishFailRepolishEnabled: true,
        designFoundationV2: true
    )

    public var isAnyExperimentActive: Bool {
        self != .classic
    }

    public var isAllDreamEnabled: Bool {
        self == .dreamPreset
    }
}

public final class DictationChannel: @unchecked Sendable {
    public enum Signal: String, Sendable {
        case command
        case state
        case liveActivity
    }

    /// The app's link that turns the keyboard's session on (the keyboard
    /// opens it when no session is alive).
    public static let startURL = URL(string: "voxt://dictation")!
    /// The keyboard's link that opens the main Voxt app directly.
    public static let appURL = URL(string: "voxt://open")!
    /// The keyboard's link that opens History.
    public static let historyURL = URL(string: "voxt://history")!

    /// Whether url is the keyboard's History link.
    public static func isHistory(_ url: URL) -> Bool {
        url.scheme == "voxt" && url.host == "history"
    }

    /// Whether url is the keyboard's link.
    public static func isStart(_ url: URL) -> Bool {
        url.scheme == "voxt" && url.host == "dictation"
    }

    /// Deep link used by the Live Activity / Dynamic Island to jump straight to the active recording screen.
    public static let recordingURL = URL(string: "voxt://recording")!

    /// Whether url asks the app to focus the active Voice recording screen.
    public static func isRecording(_ url: URL) -> Bool {
        url.scheme?.lowercased() == "voxt" && url.host?.lowercased() == "recording"
    }

    /// Deep link from the keyboard directly to Manage models to compile an uncompiled local model in the foreground.
    public static let localModelsCompileURL = URL(string: "voxt://settings/local-models?compile=1")!

    /// Whether url asks the app to open Manage models for local ANE models.
    public static func isLocalModelsSettings(_ url: URL) -> Bool {
        url.scheme?.lowercased() == "voxt"
            && url.host?.lowercased() == "settings"
            && url.path.lowercased() == "/local-models"
    }

    /// Deep link from the keyboard post-dismiss pill directly to Settings -> Voxt keyboard mic toggle.
    public static let keyboardMicSettingsURL = URL(string: "voxt://settings/mic")!

    /// Whether url asks the app to jump straight to Settings -> Voxt keyboard mic toggle.
    public static func isKeyboardMicSettings(_ url: URL) -> Bool {
        url.scheme?.lowercased() == "voxt"
            && url.host?.lowercased() == "settings"
            && url.path.lowercased() == "/mic"
    }

    /// The App Group both targets name in their Info.plist (VoxtAppGroup),
    /// set from the build setting VOXT_APP_GROUP.
    public static var appGroup: String? {
        guard let group = Bundle.main.object(forInfoDictionaryKey: "VoxtAppGroup") as? String, !group.isEmpty else { return nil }
        return group
    }

    /// The channel in the App Group's container; nil when the container
    /// cannot be opened (a keyboard without full access, or no group).
    public static func shared(group: String? = appGroup) -> DictationChannel? {
        guard let group, let container = FileManager.default.containerURL(forSecurityApplicationGroupIdentifier: group) else { return nil }
        return DictationChannel(directory: container.appendingPathComponent("Dictation", isDirectory: true), name: group)
    }

    let directory: URL
    /// Prefixes the Darwin notifications, which are system-wide.
    let name: String
    private let lock = NSLock()
    private let encoder = JSONEncoder()
    private let decoder = JSONDecoder()
    private var directoryCreated = false
    private let commandURL: URL
    private let stateURL: URL
    private let ackURL: URL
    private let languageURL: URL
    private let experimentalMicURL: URL
    private let uiLabURL: URL
    private let preferredAudioInputURL: URL
    private let audioInputPreferencesURL: URL
    private let diagEnabledURL: URL
    private let keyboardDiagURL: URL
    /// Shared SQLite3 WAL diagnostics database used by both Main App and Keyboard Extension.
    public let diagnosticsDatabaseURL: URL
    private var diagnosticsStore: DiagnosticsStore?
    private let trackedInsertionURL: URL
    private let learnedTermsURL: URL
    private let knownTermsURL: URL
    private let correctionHistoryURL: URL
    private let pendingAutoRecordURL: URL
    private let pendingHistoryURL: URL
    private let pendingHistoryAudioDir: URL
    private let pendingInKeyboardResultURL: URL
    private let inKeyboardProcessingURL: URL
    private let retryableInKeyboardURL: URL
    private let retryableInKeyboardAudioURL: URL
    private let interruptedInKeyboardURL: URL
    private let interruptedInKeyboardAudioURL: URL
    private let activeSpoolMetaURL: URL
    private let activeSpoolAudioURL: URL
    private let liveActivityCommandURL: URL
    private let mainAppRecordingURL: URL
    private var lastLiveActivityCommandID = 0
    private let spoolQueue = DispatchQueue(label: "voxt.dictation.activeSpool", qos: .utility)
    private var activeSpoolHandle: FileHandle?
    private var cachedLanguageStat: FileStatKey?
    private var cachedLanguagePref: LanguagePreference?
    private var diagEnabledCache: (mtime: Date?, enabled: Bool)?
    public static let minimumRescuablePCMBytes = 16_000 // 0.5 s @ 16 kHz mono PCM16

    public init(directory: URL, name: String) {
        self.directory = directory
        self.name = name
        commandURL = directory.appendingPathComponent("command.json")
        stateURL = directory.appendingPathComponent("state.json")
        ackURL = directory.appendingPathComponent("ack.json")
        languageURL = directory.appendingPathComponent("language.json")
        experimentalMicURL = directory.appendingPathComponent("experimental_mic.json")
        uiLabURL = directory.appendingPathComponent("ui_lab.json")
        preferredAudioInputURL = directory.appendingPathComponent("preferred_audio_input.json")
        audioInputPreferencesURL = directory.appendingPathComponent("audio_input_preferences.json")
        diagEnabledURL = directory.appendingPathComponent("diag_enabled.json")
        keyboardDiagURL = directory.appendingPathComponent("keyboard_diag.json")
        diagnosticsDatabaseURL = directory.appendingPathComponent("diagnostics.sqlite")
        trackedInsertionURL = directory.appendingPathComponent("tracked_insertion.json")
        learnedTermsURL = directory.appendingPathComponent("learned_terms.json")
        knownTermsURL = directory.appendingPathComponent("known_terms.json")
        correctionHistoryURL = directory.appendingPathComponent("correction_history.json")
        pendingAutoRecordURL = directory.appendingPathComponent("pending_auto_record.json")
        pendingHistoryURL = directory.appendingPathComponent("pending_history.json")
        pendingHistoryAudioDir = directory.appendingPathComponent("pending_history_audio", isDirectory: true)
        pendingInKeyboardResultURL = directory.appendingPathComponent("pending_in_keyboard_result.json")
        inKeyboardProcessingURL = directory.appendingPathComponent("in_keyboard_processing.json")
        retryableInKeyboardURL = directory.appendingPathComponent("retryable_in_keyboard.json")
        retryableInKeyboardAudioURL = directory.appendingPathComponent("retryable_in_keyboard.pcm")
        interruptedInKeyboardURL = directory.appendingPathComponent("interrupted_in_keyboard.json")
        interruptedInKeyboardAudioURL = directory.appendingPathComponent("interrupted_in_keyboard.pcm")
        activeSpoolMetaURL = directory.appendingPathComponent("kb_active_spool.json")
        activeSpoolAudioURL = directory.appendingPathComponent("kb_active_spool.pcm")
        liveActivityCommandURL = directory.appendingPathComponent("live_activity_command.json")
        mainAppRecordingURL = directory.appendingPathComponent("main_app_recording.json")
    }

    deinit {
        try? activeSpoolHandle?.close()
    }

    private struct ResultAck: Codable {
        var resultID: Int
    }

    private struct FileStatKey: Equatable {
        var inode: UInt64
        var mtimeSec: Int
        var mtimeNsec: Int
        var size: Int64
    }

    private struct LanguagePreference: Codable {
        var language: String
        var resolved: String?
    }

    private struct DiagnosticsFlag: Codable {
        var enabled: Bool
    }

    private struct MainAppRecordingFlag: Codable {
        var active: Bool
        var updatedAt: Date
    }

    public struct KeyboardDiagnosticEntry: Codable, Equatable, Sendable {
        public var timestamp: Date
        public var event: String
        public var detail: String

        public init(timestamp: Date = Date(), event: String, detail: String = "") {
            self.timestamp = timestamp
            self.event = event
            self.detail = detail
        }
    }

    func notificationName(_ signal: Signal) -> String { "\(name).dictation.\(signal.rawValue)" }

    public func send(_ command: DictationCommand) throws {
        try write(command, to: commandURL)
        post(.command)
    }

    public func command() -> DictationCommand? {
        read(DictationCommand.self, from: commandURL)
    }

    private var appearedURL: URL { directory.appendingPathComponent("appeared.json") }
    private struct Appeared: Codable { var at: Date }

    /// The keyboard came on screen: the app loads its local models back, so the press after it does not wait for them.
    public func keyboardAppeared(at: Date = Date()) throws {
        try write(Appeared(at: at), to: appearedURL)
        post(.command)
    }

    public func appeared() -> Date? { read(Appeared.self, from: appearedURL)?.at }

    public func publish(_ state: DictationState) throws {
        try write(state, to: stateURL)
        post(.state)
    }

    public func state() -> DictationState? {
        read(DictationState.self, from: stateURL)
    }

    /// True while the Main App's own VoiceSession is actively recording/busy (checked by the
    /// keyboard extension before starting WebKit `getUserMedia`, even when `DictationHost` is `.off`).
    public var mainAppRecording: Bool {
        let now = Date()
        if let flag = read(MainAppRecordingFlag.self, from: mainAppRecordingURL) {
            if flag.active && now.timeIntervalSince(flag.updatedAt) <= 14_400 {
                return true
            }
            if !flag.active {
                if let s = state(), s.isAlive(at: now), s.mainAppRecording {
                    return true
                }
                return false
            }
        }
        if let s = state(), s.isAlive(at: now), s.mainAppRecording {
            return true
        }
        return false
    }

    /// Persists whether the Main App's own VoiceSession is actively recording/busy.
    public func setMainAppRecording(_ active: Bool, now: Date = Date()) {
        try? write(MainAppRecordingFlag(active: active, updatedAt: now), to: mainAppRecordingURL)
        post(.state)
    }

    /// Tells the app that the keyboard has handled resultID, so the app can
    /// remove the answer text from state.json without racing command.json.
    public func acknowledge(_ resultID: Int) throws {
        try write(ResultAck(resultID: resultID), to: ackURL)
        post(.command)
    }

    /// The highest resultID acknowledged by the keyboard, or 0 when none.
    public func acknowledgedResultID() -> Int {
        read(ResultAck.self, from: ackURL)?.resultID ?? 0
    }

    private func fileStatKey(at url: URL) -> FileStatKey? {
        #if canImport(Darwin)
        var st = stat()
        guard url.withUnsafeFileSystemRepresentation({ ptr -> Int32 in
            guard let ptr else { return -1 }
            return lstat(ptr, &st)
        }) == 0 else {
            return nil
        }
        return FileStatKey(
            inode: UInt64(st.st_ino),
            mtimeSec: st.st_mtimespec.tv_sec,
            mtimeNsec: st.st_mtimespec.tv_nsec,
            size: Int64(st.st_size)
        )
        #else
        return nil
        #endif
    }

    private func readLanguagePreference() -> LanguagePreference? {
        lock.lock()
        defer { lock.unlock() }
        guard let statKey = fileStatKey(at: languageURL) else {
            return nil
        }
        if statKey == cachedLanguageStat, let cached = cachedLanguagePref {
            return cached
        }
        guard let data = try? Data(contentsOf: languageURL),
              let pref = try? decoder.decode(LanguagePreference.self, from: data) else {
            return nil
        }
        cachedLanguageStat = statKey
        cachedLanguagePref = pref
        return pref
    }

    /// Stores the app's UI language preference ("", "en", "zh-Hans", ...) and optional
    /// Main App resolved fallback so Keyboard and Live Activity share one language SSOT.
    public func setLanguage(_ tag: String, resolved: String? = nil) throws {
        let explicit = AppLocalization.match(tag)
        let effectiveResolved = explicit ?? resolved.flatMap(AppLocalization.match)
        let pref = LanguagePreference(language: tag, resolved: effectiveResolved)
        try write(pref, to: languageURL)
        lock.lock()
        cachedLanguagePref = pref
        cachedLanguageStat = fileStatKey(at: languageURL)
        lock.unlock()
        post(.state)
    }

    /// Reads the app's UI language preference, or "" when unset.
    public func language() -> String {
        readLanguagePreference()?.language ?? ""
    }

    /// Returns the authoritative SSOT UI language tag ("zh-Hans", "en", ...),
    /// falling back to the Main App's resolved locale when preference is "" (Follow System).
    /// Returns `nil` when `language.json` is missing or transiently unreadable so callers
    /// keep their last valid language instead of flashing back to English.
    public func resolvedLanguage() -> String? {
        guard let pref = readLanguagePreference() else { return nil }
        if let explicit = AppLocalization.match(pref.language) { return explicit }
        if let resolved = pref.resolved.flatMap(AppLocalization.match) { return resolved }
        return ""
    }

    /// Stores private UI Lab experiment switches shared between Main App and Keyboard Extension.
    public func setUILabConfig(_ config: UILabConfig) throws {
        try write(config, to: uiLabURL)
        post(.state)
    }

    /// Reads private UI Lab experiment switches, defaulting to `.classic` when unset.
    public func uiLabConfig() -> UILabConfig {
        read(UILabConfig.self, from: uiLabURL) ?? .classic
    }

    /// Stores the user's explicit preferred microphone input across Main App and Keyboard Extension.
    /// Passing `nil` clears the override and returns to Automatic routing.
    public func setPreferredAudioInput(_ pref: PreferredAudioInput?) throws {
        if let pref {
            try write(pref, to: preferredAudioInputURL)
        } else if FileManager.default.fileExists(atPath: preferredAudioInputURL.path) {
            try FileManager.default.removeItem(at: preferredAudioInputURL)
        }
        post(.state)
    }

    /// Reads the persisted explicit preferred microphone input, or `nil` when Automatic.
    public func preferredAudioInput() -> PreferredAudioInput? {
        read(PreferredAudioInput.self, from: preferredAudioInputURL)
    }

    /// Reads Strategy A per-external-device microphone overrides.
    public func audioInputPreferences() -> AudioInputRoutePreferences {
        read(AudioInputRoutePreferences.self, from: audioInputPreferencesURL) ?? AudioInputRoutePreferences()
    }

    /// Saves or clears a microphone override strictly for the current external-device context.
    /// When no external device is connected, only clears the legacy global file if `nil`.
    public func setPreferredAudioInput(_ pref: PreferredAudioInput?, for availableInputs: [AudioInputOption]) throws {
        var prefs = audioInputPreferences()
        prefs.set(pref, for: availableInputs)
        if prefs.overrides.isEmpty {
            if FileManager.default.fileExists(atPath: audioInputPreferencesURL.path) {
                try FileManager.default.removeItem(at: audioInputPreferencesURL)
            }
        } else {
            try write(prefs, to: audioInputPreferencesURL)
        }
        // Clear legacy global override whenever Strategy A writes an explicit context entry
        // so leaving Tesla to connect AirPods never falls back to a stale global lock.
        if FileManager.default.fileExists(atPath: preferredAudioInputURL.path) {
            try? FileManager.default.removeItem(at: preferredAudioInputURL)
        }
        post(.state)
    }

    /// Resolves the effective microphone preference for `availableInputs`.
    /// Returns `nil` (Automatic) when no external device is connected or when the current
    /// external-device context has no saved override.
    public func resolvedPreferredAudioInput(for availableInputs: [AudioInputOption]) -> PreferredAudioInput? {
        audioInputPreferences().resolve(for: availableInputs)
    }

    /// Stores the non-secret Developer Option config for optional experimental
    /// in-keyboard capture. Default is disabled (nil / enabled == false).
    public func setExperimentalMicConfig(_ config: ExperimentalKeyboardMicConfig) throws {
        try write(config, to: experimentalMicURL)
        post(.state)
    }

    /// Reads the optional experimental in-keyboard capture config (nil when unset).
    public func experimentalMicConfig() -> ExperimentalKeyboardMicConfig? {
        read(ExperimentalKeyboardMicConfig.self, from: experimentalMicURL)
    }

    /// Lightweight `stat()` stamp (mtime + file size) for `experimental_mic.json` so
    /// the keyboard extension can cache the decoded ~14 KB config without re-reading
    /// and JSON-decoding it on the main thread during every 1 s poll.
    public func experimentalMicConfigStamp() -> String? {
        guard let attrs = try? FileManager.default.attributesOfItem(atPath: experimentalMicURL.path),
              let modified = attrs[.modificationDate] as? Date,
              let size = attrs[.size] as? NSNumber else {
            return nil
        }
        return "\(modified.timeIntervalSinceReferenceDate):\(size.intValue)"
    }

    /// Syncs whether Debug Diagnostics logging is enabled so the keyboard extension
    /// process records its own errors/fallbacks into the shared App Group ring buffer.
    public func setDiagnosticsEnabled(_ enabled: Bool) throws {
        try write(DiagnosticsFlag(enabled: enabled), to: diagEnabledURL)
        lock.lock()
        let mtime = (try? FileManager.default.attributesOfItem(atPath: diagEnabledURL.path)[.modificationDate]) as? Date
        diagEnabledCache = (mtime, enabled)
        lock.unlock()
        if !enabled {
            clearKeyboardDiagnostics()
        }
    }

    public func isDiagnosticsEnabled() -> Bool {
        let mtime = (try? FileManager.default.attributesOfItem(atPath: diagEnabledURL.path)[.modificationDate]) as? Date
        lock.lock()
        if let cached = diagEnabledCache, cached.mtime == mtime {
            lock.unlock()
            return cached.enabled
        }
        lock.unlock()
        let enabled = read(DiagnosticsFlag.self, from: diagEnabledURL)?.enabled ?? true
        lock.lock()
        diagEnabledCache = (mtime, enabled)
        lock.unlock()
        return enabled
    }

    /// Writes a structured local performance run from the keyboard extension process
    /// into the shared App Group SQLite store (`INSERT OR IGNORE` deduplicates by `id`).
    public func recordKeyboardTelemetryRun(_ run: DiagnosticsStore.TelemetryRun) {
        guard isDiagnosticsEnabled() else { return }
        resolvedDiagnosticsStore()?.recordTelemetryRun(run)
    }

    /// Appends a diagnostic event from the keyboard extension process when Debug
    /// Diagnostics is enabled (capped at 120 most recent entries, never logs secrets).
    private func resolvedDiagnosticsStore() -> DiagnosticsStore? {
        lock.lock()
        defer { lock.unlock() }
        if let existing = diagnosticsStore { return existing }
        if let opened = try? DiagnosticsStore(url: diagnosticsDatabaseURL) {
            diagnosticsStore = opened
            return opened
        }
        return nil
    }

    public func appendKeyboardDiagnostic(event: String, detail: String = "") {
        guard isDiagnosticsEnabled() else { return }
        let safeDetail = String(detail.prefix(500))
        if let store = resolvedDiagnosticsStore() {
            let fields = safeDetail.isEmpty ? [:] : ["detail": safeDetail]
            store.append(
                DiagnosticsStore.Row(
                    source: "keyboard",
                    category: "keyboard",
                    name: event,
                    fields: fields
                ),
                maxRowsPerSource: 600
            )
            return
        }
        var entries = read([KeyboardDiagnosticEntry].self, from: keyboardDiagURL) ?? []
        entries.append(KeyboardDiagnosticEntry(event: event, detail: safeDetail))
        if entries.count > 120 {
            entries.removeFirst(entries.count - 120)
        }
        try? write(entries, to: keyboardDiagURL)
    }

    /// Returns the total number of diagnostic events recorded by the keyboard extension without decoding JSON rows.
    public func keyboardDiagnosticCount() -> Int {
        if let store = resolvedDiagnosticsStore() {
            return store.count(source: "keyboard")
        }
        return keyboardDiagnostics().count
    }

    /// Reads diagnostic events recorded by the keyboard extension process.
    public func keyboardDiagnostics() -> [KeyboardDiagnosticEntry] {
        if let store = resolvedDiagnosticsStore() {
            let rows = store.query(source: "keyboard", limit: 600)
            if !rows.isEmpty {
                return rows.map { row in
                    KeyboardDiagnosticEntry(
                        timestamp: row.timestamp,
                        event: row.name,
                        detail: row.fields["detail"] ?? ""
                    )
                }
            }
        }
        return read([KeyboardDiagnosticEntry].self, from: keyboardDiagURL) ?? []
    }

    /// Clears recorded keyboard extension diagnostic events.
    public func clearKeyboardDiagnostics() {
        resolvedDiagnosticsStore()?.clear(source: "keyboard")
        lock.lock()
        defer { lock.unlock() }
        try? FileManager.default.removeItem(at: keyboardDiagURL)
    }

    // MARK: - Edit-to-Dictionary Learning

    /// Persists the most recent keyboard insertion so edits made after switching
    /// away to another keyboard and back can still be detected safely.
    public func saveTrackedInsertion(_ tracked: TrackedInsertion) {
        try? write(tracked, to: trackedInsertionURL)
    }

    /// Reads the most recent keyboard insertion snapshot, if any.
    public func trackedInsertion() -> TrackedInsertion? {
        read(TrackedInsertion.self, from: trackedInsertionURL)
    }

    /// Clears the tracked keyboard insertion snapshot once learned, undone, or dismissed.
    public func clearTrackedInsertion() {
        lock.lock()
        defer { lock.unlock() }
        try? FileManager.default.removeItem(at: trackedInsertionURL)
    }

    /// Queues a dictionary correction accepted from the keyboard extension and
    /// signals the container app so it persists immediately for the next dictation.
    public func appendLearnedTerm(_ suggestion: DictionarySuggestion) {
        var pending = read([DictionarySuggestion].self, from: learnedTermsURL) ?? []
        if !pending.contains(suggestion) {
            pending.append(suggestion)
            if pending.count > 64 {
                pending.removeFirst(pending.count - 64)
            }
            try? write(pending, to: learnedTermsURL)
        }
        post(.command)
    }

    /// Atomically reads and clears all pending dictionary corrections queued by the keyboard.
    public func drainLearnedTerms() -> [DictionarySuggestion] {
        lock.lock()
        defer { lock.unlock() }
        guard let data = try? Data(contentsOf: learnedTermsURL),
              let items = try? decoder.decode([DictionarySuggestion].self, from: data) else {
            return []
        }
        try? FileManager.default.removeItem(at: learnedTermsURL)
        return items
    }

    /// Syncs the app's current dictionary terms/aliases so the keyboard never
    /// suggests adding an entry that is already known.
    public func setKnownTerms(_ terms: [KnownDictionaryTerm]) {
        try? write(terms, to: knownTermsURL)
    }

    /// Reads the app's known dictionary terms/aliases.
    public func knownTerms() -> [KnownDictionaryTerm] {
        read([KnownDictionaryTerm].self, from: knownTermsURL) ?? []
    }

    /// Returns how many times an ordinary term was previously corrected within the repeat window.
    public func correctionCount(for normalizedTerm: String, now: Date = Date()) -> Int {
        let key = normalizedTerm.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !key.isEmpty else { return 0 }
        let entries = read([CorrectionHistoryEntry].self, from: correctionHistoryURL) ?? []
        guard let hit = entries.first(where: { $0.normalizedTerm == key }),
              now.timeIntervalSince(hit.lastSeenAt) <= DictionaryLearner.repeatWindowSeconds else {
            return 0
        }
        return hit.count
    }

    /// Increments the silent repeat-correction counter for an ordinary term (Tier 3 memory).
    public func recordDeferredCorrection(term: String, now: Date = Date()) {
        let key = term.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !key.isEmpty else { return }
        var entries = (read([CorrectionHistoryEntry].self, from: correctionHistoryURL) ?? [])
            .filter { now.timeIntervalSince($0.lastSeenAt) <= DictionaryLearner.repeatWindowSeconds }
        if let idx = entries.firstIndex(where: { $0.normalizedTerm == key }) {
            entries[idx].count += 1
            entries[idx].lastSeenAt = now
        } else {
            entries.append(CorrectionHistoryEntry(normalizedTerm: key, count: 1, lastSeenAt: now))
        }
        if entries.count > 100 {
            entries.sort { $0.lastSeenAt > $1.lastSeenAt }
            entries = Array(entries.prefix(100))
        }
        try? write(entries, to: correctionHistoryURL)
    }

    /// Clears a term's deferred counter once the user adds or dismisses it.
    public func clearDeferredCorrection(term: String) {
        let key = term.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !key.isEmpty else { return }
        var entries = read([CorrectionHistoryEntry].self, from: correctionHistoryURL) ?? []
        let before = entries.count
        entries.removeAll { $0.normalizedTerm == key }
        if entries.count != before {
            try? write(entries, to: correctionHistoryURL)
        }
    }

    // MARK: - Auto-Record on Return After Wake

    /// Marks that the user tapped Speak while offline and wants recording to start
    /// automatically the instant they return to the keyboard after waking the app.
    public func setPendingAutoRecord(_ pending: PendingAutoRecord) {
        try? write(pending, to: pendingAutoRecordURL)
    }

    /// Reads a fresh pending auto-record request without consuming it (nil if absent or expired).
    public func peekPendingAutoRecord(now: Date = Date(), maxAge: TimeInterval = 30) -> PendingAutoRecord? {
        lock.lock()
        defer { lock.unlock() }
        guard let data = try? Data(contentsOf: pendingAutoRecordURL),
              let pending = try? decoder.decode(PendingAutoRecord.self, from: data),
              now.timeIntervalSince(pending.requestedAt) <= maxAge else {
            return nil
        }
        return pending
    }

    /// Atomically consumes a fresh pending auto-record request (nil if absent or expired).
    public func consumePendingAutoRecord(now: Date = Date(), maxAge: TimeInterval = 30) -> PendingAutoRecord? {
        lock.lock()
        defer { lock.unlock() }
        guard let data = try? Data(contentsOf: pendingAutoRecordURL),
              let pending = try? decoder.decode(PendingAutoRecord.self, from: data) else {
            return nil
        }
        try? FileManager.default.removeItem(at: pendingAutoRecordURL)
        guard now.timeIntervalSince(pending.requestedAt) <= maxAge else {
            return nil
        }
        return pending
    }

    /// Clears any pending auto-record request.
    public func clearPendingAutoRecord() {
        lock.lock()
        defer { lock.unlock() }
        try? FileManager.default.removeItem(at: pendingAutoRecordURL)
    }

    // MARK: - In-Keyboard Dismiss / Reload Continuity

    /// Persists an in-keyboard result that completed while dismissed so it survives
    /// keyboard extension process termination and auto-inserts/recovers on reopen.
    public func savePendingInKeyboardResult(_ result: PendingInKeyboardResult) {
        try? write(result, to: pendingInKeyboardResultURL)
        post(.state)
    }

    /// Persists an active in-keyboard processing state so reopening the keyboard displays
    /// "Finishing previous…" instead of appearing idle while waiting on ASR/LLM.
    public func saveInKeyboardProcessing(_ state: InKeyboardProcessingState) {
        try? write(state, to: inKeyboardProcessingURL)
    }

    /// Reads a persisted in-keyboard processing state, deleting it when expired or
    /// when written by a prior keyboard extension process that is no longer alive.
    public func peekInKeyboardProcessing(
        maxAge: TimeInterval = 180,
        now: Date = Date(),
        currentProcessID: Int32 = ProcessInfo.processInfo.processIdentifier
    ) -> InKeyboardProcessingState? {
        lock.lock()
        defer { lock.unlock() }
        guard let data = try? Data(contentsOf: inKeyboardProcessingURL),
              let state = try? decoder.decode(InKeyboardProcessingState.self, from: data) else {
            return nil
        }
        if let pid = state.processID, pid != currentProcessID {
            try? FileManager.default.removeItem(at: inKeyboardProcessingURL)
            return nil
        }
        guard now.timeIntervalSince(state.startedAt) <= maxAge else {
            try? FileManager.default.removeItem(at: inKeyboardProcessingURL)
            return nil
        }
        return state
    }

    /// Clears any persisted in-keyboard processing state.
    public func clearInKeyboardProcessing() {
        lock.lock()
        defer { lock.unlock() }
        try? FileManager.default.removeItem(at: inKeyboardProcessingURL)
    }

    /// Reads a persisted pending in-keyboard result WITHOUT deleting it while fresh.
    /// Removes the file only when expired (> `maxAge`).
    public func peekPendingInKeyboardResult(maxAge: TimeInterval = 24 * 60 * 60, now: Date = Date()) -> PendingInKeyboardResult? {
        lock.lock()
        defer { lock.unlock() }
        guard let data = try? Data(contentsOf: pendingInKeyboardResultURL),
              let pending = try? decoder.decode(PendingInKeyboardResult.self, from: data) else {
            return nil
        }
        guard now.timeIntervalSince(pending.createdAt) <= maxAge else {
            try? FileManager.default.removeItem(at: pendingInKeyboardResultURL)
            return nil
        }
        return pending
    }

    /// Consumes a fresh persisted in-keyboard result if within `maxAge`.
    public func consumePendingInKeyboardResult(maxAge: TimeInterval = 300, now: Date = Date()) -> PendingInKeyboardResult? {
        lock.lock()
        defer { lock.unlock() }
        guard let data = try? Data(contentsOf: pendingInKeyboardResultURL),
              let pending = try? decoder.decode(PendingInKeyboardResult.self, from: data) else {
            return nil
        }
        try? FileManager.default.removeItem(at: pendingInKeyboardResultURL)
        guard now.timeIntervalSince(pending.createdAt) <= maxAge else {
            return nil
        }
        return pending
    }

    /// Clears any persisted pending in-keyboard result.
    public func clearPendingInKeyboardResult() {
        lock.lock()
        defer { lock.unlock() }
        try? FileManager.default.removeItem(at: pendingInKeyboardResultURL)
    }

    /// Persists a failed in-keyboard (Route B) take and its 16 kHz mono PCM16 audio
    /// so the keyboard's Retry button can re-run transcription directly in-keyboard
    /// even across extension reloads.
    public func saveRetryableInKeyboardTake(_ take: RetryableInKeyboardTake, pcm16: Data) {
        lock.lock()
        defer { lock.unlock() }
        if !directoryCreated {
            try? FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            directoryCreated = true
        }
        #if os(iOS)
        let options: Data.WritingOptions = [.atomic, .completeFileProtectionUntilFirstUserAuthentication]
        #else
        let options: Data.WritingOptions = .atomic
        #endif
        if !pcm16.isEmpty {
            try? pcm16.write(to: retryableInKeyboardAudioURL, options: options)
        } else {
            try? FileManager.default.removeItem(at: retryableInKeyboardAudioURL)
        }
        if let data = try? encoder.encode(take) {
            try? data.write(to: retryableInKeyboardURL, options: options)
        }
    }

    /// Reads a persisted failed in-keyboard take and its PCM16 audio without deleting it
    /// while fresh. Removes the files only if expired (> `maxAge`).
    public func peekRetryableInKeyboardTake(
        maxAge: TimeInterval = 24 * 60 * 60,
        now: Date = Date()
    ) -> (take: RetryableInKeyboardTake, pcm16: Data)? {
        lock.lock()
        defer { lock.unlock() }
        guard let data = try? Data(contentsOf: retryableInKeyboardURL),
              let take = try? decoder.decode(RetryableInKeyboardTake.self, from: data) else {
            return nil
        }
        guard now.timeIntervalSince(take.createdAt) <= maxAge else {
            try? FileManager.default.removeItem(at: retryableInKeyboardURL)
            try? FileManager.default.removeItem(at: retryableInKeyboardAudioURL)
            return nil
        }
        let pcm = (try? Data(contentsOf: retryableInKeyboardAudioURL)) ?? Data()
        guard !pcm.isEmpty else {
            try? FileManager.default.removeItem(at: retryableInKeyboardURL)
            try? FileManager.default.removeItem(at: retryableInKeyboardAudioURL)
            return nil
        }
        return (take: take, pcm16: pcm)
    }

    /// Clears any persisted retryable in-keyboard take and its audio.
    public func clearRetryableInKeyboardTake() {
        lock.lock()
        defer { lock.unlock() }
        try? FileManager.default.removeItem(at: retryableInKeyboardURL)
        try? FileManager.default.removeItem(at: retryableInKeyboardAudioURL)
    }

    /// Persists an in-keyboard recording interrupted by keyboard dismiss along with
    /// the 16 kHz mono PCM16 audio already captured, so reopening the keyboard
    /// automatically resumes recording seamlessly.
    public func saveInterruptedInKeyboardRecording(_ recording: InterruptedInKeyboardRecording, pcm16: Data) {
        lock.lock()
        if !directoryCreated {
            try? FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            directoryCreated = true
        }
        #if os(iOS)
        let options: Data.WritingOptions = [.atomic, .completeFileProtectionUntilFirstUserAuthentication]
        #else
        let options: Data.WritingOptions = .atomic
        #endif
        if !pcm16.isEmpty {
            try? pcm16.write(to: interruptedInKeyboardAudioURL, options: options)
        } else {
            try? FileManager.default.removeItem(at: interruptedInKeyboardAudioURL)
        }
        if let data = try? encoder.encode(recording) {
            try? data.write(to: interruptedInKeyboardURL, options: options)
        }
        lock.unlock()
        // Audio is now durably persisted in interrupted_in_keyboard.*; clear any active spool
        // so Main App rescue never creates duplicate History entries.
        clearActiveInKeyboardSpool()
    }

    /// Reads an interrupted in-keyboard recording (and its captured PCM16 prefix) WITHOUT
    /// deleting it from disk while fresh (within `maxAge`). If expired (> `maxAge`), deletes
    /// the interrupted files and rescues >= 0.5 s (`16_000` bytes) into `pending_history.json`.
    public func peekInterruptedInKeyboardRecording(
        now: Date = Date(),
        maxAge: TimeInterval = 60
    ) -> (recording: InterruptedInKeyboardRecording, pcm16: Data)? {
        var expiredRescue: (recording: InterruptedInKeyboardRecording, pcm16: Data)?
        let fresh: (recording: InterruptedInKeyboardRecording, pcm16: Data)? = {
            lock.lock()
            defer { lock.unlock() }
            guard let data = try? Data(contentsOf: interruptedInKeyboardURL),
                  let recording = try? decoder.decode(InterruptedInKeyboardRecording.self, from: data) else {
                return nil
            }
            let pcm = (try? Data(contentsOf: interruptedInKeyboardAudioURL)) ?? Data()
            guard now.timeIntervalSince(recording.interruptedAt) <= maxAge else {
                try? FileManager.default.removeItem(at: interruptedInKeyboardURL)
                try? FileManager.default.removeItem(at: interruptedInKeyboardAudioURL)
                if pcm.count >= Self.minimumRescuablePCMBytes {
                    expiredRescue = (recording, pcm)
                }
                return nil
            }
            return (recording: recording, pcm16: pcm)
        }()
        if let expiredRescue {
            appendPendingHistory(
                makeInterruptedHistoryItem(recording: expiredRescue.recording, pcmByteCount: expiredRescue.pcm16.count),
                pcm16: expiredRescue.pcm16
            )
        }
        return fresh
    }

    /// Deletes persisted `interrupted_in_keyboard.*` files after resume has succeeded.
    public func commitInterruptedInKeyboardRecordingConsumed() {
        clearInterruptedInKeyboardRecording()
    }

    /// Consumes an interrupted in-keyboard recording (and its captured PCM16 prefix)
    /// if the user returns to the keyboard within `maxAge`.
    public func consumeInterruptedInKeyboardRecording(
        maxAge: TimeInterval = 60,
        now: Date = Date()
    ) -> (recording: InterruptedInKeyboardRecording, pcm16: Data)? {
        guard let peeked = peekInterruptedInKeyboardRecording(now: now, maxAge: maxAge) else {
            return nil
        }
        commitInterruptedInKeyboardRecordingConsumed()
        return peeked
    }

    /// Clears any interrupted in-keyboard recording state.
    public func clearInterruptedInKeyboardRecording() {
        lock.lock()
        defer { lock.unlock() }
        try? FileManager.default.removeItem(at: interruptedInKeyboardURL)
        try? FileManager.default.removeItem(at: interruptedInKeyboardAudioURL)
    }

    // MARK: - Active Incremental Disk Spool (Crash / Jetsam Recovery)

    /// Begins an append-only active recording spool in the shared App Group so sudden
    /// keyboard extension kills (Jetsam / lock without `disappear()`) never lose speech.
    public func beginActiveInKeyboardSpool(
        metadata: InterruptedInKeyboardRecording,
        initialPCM: Data = Data()
    ) {
        let encodedMeta = try? encoder.encode(metadata)
        spoolQueue.sync {
            closeActiveSpoolHandleLocked()
            try? FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            #if os(iOS)
            let options: Data.WritingOptions = [.atomic, .completeFileProtectionUntilFirstUserAuthentication]
            #else
            let options: Data.WritingOptions = .atomic
            #endif
            if let encodedMeta {
                try? encodedMeta.write(to: activeSpoolMetaURL, options: options)
            }
            try? initialPCM.write(to: activeSpoolAudioURL, options: options)
            if let handle = try? FileHandle(forWritingTo: activeSpoolAudioURL) {
                _ = try? handle.seekToEnd()
                activeSpoolHandle = handle
            }
        }
    }

    /// Flushes any pending spool writes synchronously on `spoolQueue` (used by tests).
    public func flushActiveInKeyboardSpool() {
        spoolQueue.sync {
            try? activeSpoolHandle?.synchronize()
        }
    }

    /// Appends a 16 kHz mono PCM16 chunk to the active App Group spool file.
    public func appendActiveInKeyboardSpool(_ pcm16: Data) {
        guard !pcm16.isEmpty else { return }
        spoolQueue.sync {
            if let handle = activeSpoolHandle,
               FileManager.default.fileExists(atPath: activeSpoolAudioURL.path) {
                do {
                    try handle.seekToEnd()
                    try handle.write(contentsOf: pcm16)
                    return
                } catch {
                    closeActiveSpoolHandleLocked()
                }
            }
            guard FileManager.default.fileExists(atPath: activeSpoolMetaURL.path) else { return }
            if !FileManager.default.fileExists(atPath: activeSpoolAudioURL.path) {
                #if os(iOS)
                let options: Data.WritingOptions = [.atomic, .completeFileProtectionUntilFirstUserAuthentication]
                #else
                let options: Data.WritingOptions = .atomic
                #endif
                try? pcm16.write(to: activeSpoolAudioURL, options: options)
                return
            }
            if let handle = try? FileHandle(forWritingTo: activeSpoolAudioURL) {
                defer { try? handle.close() }
                _ = try? handle.seekToEnd()
                try? handle.write(contentsOf: pcm16)
            }
        }
    }

    /// Closes the active spool, reads all spooled PCM16 audio, and removes the spool files.
    public func finishActiveInKeyboardSpool() -> Data {
        spoolQueue.sync {
            closeActiveSpoolHandleLocked()
            let data = (try? Data(contentsOf: activeSpoolAudioURL)) ?? Data()
            try? FileManager.default.removeItem(at: activeSpoolMetaURL)
            try? FileManager.default.removeItem(at: activeSpoolAudioURL)
            return data
        }
    }

    /// Closes and deletes any active spool files without rescuing them.
    public func clearActiveInKeyboardSpool() {
        spoolQueue.sync {
            closeActiveSpoolHandleLocked()
            try? FileManager.default.removeItem(at: activeSpoolMetaURL)
            try? FileManager.default.removeItem(at: activeSpoolAudioURL)
        }
    }

    private func closeActiveSpoolHandleLocked() {
        if let handle = activeSpoolHandle {
            try? handle.close()
            activeSpoolHandle = nil
        }
    }

    /// Moves any eligible `interrupted_in_keyboard.*` or orphaned `kb_active_spool.*`
    /// (>= 0.5 s / `16_000` bytes) into `pending_history.json` so Main App History always
    /// surfaces locked-screen or crashed keyboard recordings.
    @discardableResult
    public func rescueInterruptedRecordingToPendingHistory(
        now: Date = Date(),
        forceEvenIfFresh: Bool = false,
        maxAge: TimeInterval = 60,
        staleSpoolAge: TimeInterval = 5
    ) -> Bool {
        var rescuedAny = false

        // 1) Rescue interrupted_in_keyboard.* if expired (> maxAge) or forced.
        let interruptedToRescue: (recording: InterruptedInKeyboardRecording, pcm16: Data)? = {
            lock.lock()
            defer { lock.unlock() }
            guard let data = try? Data(contentsOf: interruptedInKeyboardURL),
                  let recording = try? decoder.decode(InterruptedInKeyboardRecording.self, from: data) else {
                return nil
            }
            guard forceEvenIfFresh || now.timeIntervalSince(recording.interruptedAt) > maxAge else {
                return nil
            }
            let pcm = (try? Data(contentsOf: interruptedInKeyboardAudioURL)) ?? Data()
            try? FileManager.default.removeItem(at: interruptedInKeyboardURL)
            try? FileManager.default.removeItem(at: interruptedInKeyboardAudioURL)
            guard pcm.count >= Self.minimumRescuablePCMBytes else { return nil }
            return (recording, pcm)
        }()
        if let interruptedToRescue {
            appendPendingHistory(
                makeInterruptedHistoryItem(
                    recording: interruptedToRescue.recording,
                    pcmByteCount: interruptedToRescue.pcm16.count
                ),
                pcm16: interruptedToRescue.pcm16
            )
            rescuedAny = true
        }

        // 2) Rescue orphaned/crashed kb_active_spool.* if untouched for > staleSpoolAge or forced.
        let spoolToRescue: (recording: InterruptedInKeyboardRecording, pcm16: Data)? = spoolQueue.sync {
            guard let metaData = try? Data(contentsOf: activeSpoolMetaURL),
                  let meta = try? decoder.decode(InterruptedInKeyboardRecording.self, from: metaData) else {
                return nil
            }
            if !forceEvenIfFresh {
                let audioAttrs = try? FileManager.default.attributesOfItem(atPath: activeSpoolAudioURL.path)
                let metaAttrs = try? FileManager.default.attributesOfItem(atPath: activeSpoolMetaURL.path)
                let audioMod = audioAttrs?[.modificationDate] as? Date
                let metaMod = metaAttrs?[.modificationDate] as? Date
                let lastTouch = [audioMod, metaMod, meta.interruptedAt].compactMap { $0 }.max() ?? meta.startedAt
                guard now.timeIntervalSince(lastTouch) > staleSpoolAge else {
                    return nil
                }
            }
            closeActiveSpoolHandleLocked()
            let pcm = (try? Data(contentsOf: activeSpoolAudioURL)) ?? Data()
            try? FileManager.default.removeItem(at: activeSpoolMetaURL)
            try? FileManager.default.removeItem(at: activeSpoolAudioURL)
            guard pcm.count >= Self.minimumRescuablePCMBytes else { return nil }
            return (meta, pcm)
        }
        if let spoolToRescue {
            appendPendingHistory(
                makeInterruptedHistoryItem(
                    recording: spoolToRescue.recording,
                    pcmByteCount: spoolToRescue.pcm16.count
                ),
                pcm16: spoolToRescue.pcm16
            )
            rescuedAny = true
        }

        return rescuedAny
    }

    private func makeInterruptedHistoryItem(
        recording: InterruptedInKeyboardRecording,
        pcmByteCount: Int
    ) -> PendingKeyboardHistoryItem {
        let seconds = Double(pcmByteCount / 2) / 16_000.0
        return PendingKeyboardHistoryItem(
            date: recording.startedAt,
            feature: recording.feature,
            speech: recording.liveTranscript,
            result: "",
            warning: "Recording interrupted — saved in History.",
            seconds: seconds,
            failedError: "Recording interrupted — tap Retry to transcribe."
        )
    }

    // MARK: - In-Keyboard History Sync

    /// Queues a completed in-keyboard dictation (with optional 16 kHz mono PCM16 audio)
    /// in the shared App Group so the main app imports it into History.
    public func appendPendingHistory(_ item: PendingKeyboardHistoryItem, pcm16: Data? = nil, archiveActiveSpool: Bool = false) {
        var entry = item
        #if os(iOS)
        let options: Data.WritingOptions = [.atomic, .completeFileProtectionUntilFirstUserAuthentication]
        #else
        let options: Data.WritingOptions = .atomic
        #endif
        var archivedFromSpool = false
        if archiveActiveSpool {
            let fileName = "\(entry.id.uuidString).pcm"
            let audioURL = pendingHistoryAudioDir.appendingPathComponent(fileName)
            spoolQueue.sync {
                try? self.activeSpoolHandle?.close()
                self.activeSpoolHandle = nil
                guard FileManager.default.fileExists(atPath: self.activeSpoolAudioURL.path) else { return }
                do {
                    try FileManager.default.createDirectory(at: self.pendingHistoryAudioDir, withIntermediateDirectories: true)
                    try? FileManager.default.removeItem(at: audioURL)
                    try FileManager.default.moveItem(at: self.activeSpoolAudioURL, to: audioURL)
                    archivedFromSpool = true
                } catch {
                    archivedFromSpool = false
                }
            }
            if archivedFromSpool {
                entry.audioFileName = fileName
            }
        }
        lock.lock()
        if !archivedFromSpool, let pcm16, !pcm16.isEmpty {
            let fileName = "\(entry.id.uuidString).pcm"
            do {
                try FileManager.default.createDirectory(at: pendingHistoryAudioDir, withIntermediateDirectories: true)
                let audioURL = pendingHistoryAudioDir.appendingPathComponent(fileName)
                try pcm16.write(to: audioURL, options: options)
                entry.audioFileName = fileName
            } catch {
                entry.audioFileName = nil
            }
        }
        var pending: [PendingKeyboardHistoryItem] = []
        if let data = try? Data(contentsOf: pendingHistoryURL),
           let decoded = try? decoder.decode([PendingKeyboardHistoryItem].self, from: data) {
            pending = decoded
        }
        pending.append(entry)
        if pending.count > 100 {
            let dropped = pending.prefix(pending.count - 100)
            for old in dropped {
                if let name = old.audioFileName {
                    try? FileManager.default.removeItem(at: pendingHistoryAudioDir.appendingPathComponent(name))
                }
            }
            pending.removeFirst(pending.count - 100)
        }
        if let data = try? encoder.encode(pending) {
            if !directoryCreated {
                try? FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
                directoryCreated = true
            }
            try? data.write(to: pendingHistoryURL, options: options)
        }
        lock.unlock()
        post(.command)
    }

    /// Atomically drains all queued in-keyboard history entries and their optional PCM16 audio.
    /// Always rescues expired interrupted recordings (> 60 s) and stale active spools (> 5 s);
    /// pass `rescueInterrupted: true` when opening Main App History to rescue even fresh
    /// interrupted or active recordings immediately.
    public func drainPendingHistory(
        rescueInterrupted: Bool = false,
        now: Date = Date()
    ) -> [(item: PendingKeyboardHistoryItem, pcm16: Data?)] {
        _ = rescueInterruptedRecordingToPendingHistory(now: now, forceEvenIfFresh: rescueInterrupted)
        lock.lock()
        defer { lock.unlock() }
        guard let data = try? Data(contentsOf: pendingHistoryURL),
              let items = try? decoder.decode([PendingKeyboardHistoryItem].self, from: data) else {
            return []
        }
        try? FileManager.default.removeItem(at: pendingHistoryURL)
        return items.map { item in
            var pcm: Data?
            if let name = item.audioFileName {
                let url = pendingHistoryAudioDir.appendingPathComponent(name)
                pcm = try? Data(contentsOf: url)
                try? FileManager.default.removeItem(at: url)
            }
            return (item: item, pcm16: pcm)
        }
    }

    private var diagnosticsURL: URL { directory.appendingPathComponent("events-on") }

    /// The diagnostics switch (Settings → Voxt keyboard, off by default), one marker file both processes read, so a
    /// shipped build turns event files on only when the user does. Off deletes the event files.
    public var diagnostics: Bool {
        get { FileManager.default.fileExists(atPath: diagnosticsURL.path) }
        set {
            if newValue {
                try? FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
                FileManager.default.createFile(atPath: diagnosticsURL.path, contents: nil)
            } else {  // off also deletes what was kept: the marker first, so a writer past its check sees it gone afterwards
                try? FileManager.default.removeItem(at: diagnosticsURL)
                eventFiles.forEach { try? FileManager.default.removeItem(at: $0) }
            }
        }
    }

    /// Both processes' event files, for the user to share.
    public var eventFiles: [URL] {
        let names = (try? FileManager.default.contentsOfDirectory(atPath: directory.path)) ?? []
        return names.filter { $0.hasPrefix("events-") && $0 != diagnosticsURL.lastPathComponent }.sorted().map(directory.appendingPathComponent)
    }

    /// This process's event file ("app", "keyboard") while diagnostics are on, else nil.
    public func events(_ process: String) -> EventStream? {
        diagnostics ? EventStream(url: directory.appendingPathComponent("events-\(process).jsonl"), marker: diagnosticsURL) : nil
    }

    /// Calls handler, on the main queue, whenever the other side posts
    /// signal, until the observation is released.
    public func observe(_ signal: Signal, handler: @escaping @Sendable () -> Void) -> DarwinObservation {
        DarwinObservation(name: notificationName(signal), handler: handler)
    }

    private func write<T: Encodable>(_ value: T, to url: URL) throws {
        lock.lock()
        defer { lock.unlock() }
        let data = try encoder.encode(value)
        if !directoryCreated {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            directoryCreated = true
        }
        #if os(iOS)
        let options: Data.WritingOptions = [.atomic, .completeFileProtectionUntilFirstUserAuthentication]
        #else
        let options: Data.WritingOptions = .atomic
        #endif
        do {
            try data.write(to: url, options: options)
        } catch let error as CocoaError where error.code == .fileNoSuchFile {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            try data.write(to: url, options: options)
        }
    }

    private func read<T: Decodable>(_ type: T.Type, from url: URL) -> T? {
        lock.lock()
        defer { lock.unlock() }
        guard let data = try? Data(contentsOf: url) else { return nil }
        return try? decoder.decode(type, from: data)
    }

    // MARK: - Live Activity Interactive Commands (Zero-Go Widget Extension -> Main App)

    public func sendLiveActivity(_ action: LiveActivityAction, now: Date = Date()) {
        let nextID: Int = lock.withLock {
            let prev: Int
            if let data = try? Data(contentsOf: liveActivityCommandURL),
               let existing = try? decoder.decode(LiveActivityCommand.self, from: data) {
                prev = existing.id
            } else {
                prev = 0
            }
            let next = max(lastLiveActivityCommandID, prev) + 1
            lastLiveActivityCommandID = next
            return next
        }
        let cmd = LiveActivityCommand(id: nextID, action: action, createdAt: now)
        try? write(cmd, to: liveActivityCommandURL)
        post(.liveActivity)
    }

    public func consumeLiveActivityCommand() -> LiveActivityCommand? {
        lock.lock()
        defer { lock.unlock() }
        guard let data = try? Data(contentsOf: liveActivityCommandURL),
              let cmd = try? decoder.decode(LiveActivityCommand.self, from: data) else {
            return nil
        }
        try? FileManager.default.removeItem(at: liveActivityCommandURL)
        return cmd
    }

    private func post(_ signal: Signal) {
        CFNotificationCenterPostNotification(CFNotificationCenterGetDarwinNotifyCenter(),
                                             CFNotificationName(notificationName(signal) as CFString), nil, nil, true)
    }
}

/// A Darwin notification observer, removed when released.
/// Uses a locked token table instead of an unretained raw object pointer so
/// callbacks arriving concurrently with `deinit` can never dereference freed memory.
public final class DarwinObservation: @unchecked Sendable {
    private static let lock = NSLock()
    private static var nextToken: UInt = 1
    private static var handlers: [UInt: @Sendable () -> Void] = [:]

    private let token: UInt
    private let name: String

    init(name: String, handler: @escaping @Sendable () -> Void) {
        self.name = name
        let token: UInt = Self.lock.withLock {
            let current = Self.nextToken
            Self.nextToken = current &+ 1
            if Self.nextToken == 0 { Self.nextToken = 1 }
            Self.handlers[current] = handler
            return current
        }
        self.token = token
        let observer = UnsafeRawPointer(bitPattern: token)
        CFNotificationCenterAddObserver(CFNotificationCenterGetDarwinNotifyCenter(), observer, { _, observer, _, _, _ in
            guard let observer else { return }
            let token = UInt(bitPattern: observer)
            let handler = DarwinObservation.lock.withLock { DarwinObservation.handlers[token] }
            guard let handler else { return }
            DispatchQueue.main.async { handler() }
        }, name as CFString, nil, .deliverImmediately)
    }

    deinit {
        Self.lock.withLock {
            _ = Self.handlers.removeValue(forKey: token)
        }
        CFNotificationCenterRemoveObserver(
            CFNotificationCenterGetDarwinNotifyCenter(),
            UnsafeRawPointer(bitPattern: token),
            CFNotificationName(name as CFString),
            nil
        )
    }
}
