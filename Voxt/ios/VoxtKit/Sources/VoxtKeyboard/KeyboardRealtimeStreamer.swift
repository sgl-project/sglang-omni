import Foundation
import VoxtBridge

/// Multi-provider pure-Swift WebSocket ASR streamer for the experimental in-keyboard
/// capture path. Supports:
/// - OpenAI Realtime Transcription (`gpt-4o-mini-transcribe`, `gpt-4o-transcribe`, `whisper-1`)
/// - Soniox Real-Time Streaming (`stt-rt-v6`, `stt-rt-v4`, `stt-rt-preview`, 16 kHz PCM + hotword terms)
/// - Alibaba Cloud / Qwen Realtime (`qwen3-asr-flash-realtime*`, 16 kHz PCM)
/// - Alibaba Cloud / Fun-ASR & Paraformer & Qwen-Audio Duplex (`fun-asr-realtime*`, etc.)
public final class KeyboardRealtimeStreamer: @unchecked Sendable {
    public enum ProtocolMode: Sendable, Equatable {
        case openaiRealtime
        case sonioxRealtime
        case aliyunRealtime
        case aliyunInference
    }

    public struct FinishOutcome: Sendable {
        public let text: String?
        public let wsConnectMs: Int
        public let completedTurns: Int
        public let fallbackReason: String?

        public init(text: String?, wsConnectMs: Int, completedTurns: Int, fallbackReason: String?) {
            self.text = text
            self.wsConnectMs = wsConnectMs
            self.completedTurns = completedTurns
            self.fallbackReason = fallbackReason
        }
    }

    private static let inputSampleRate = 16_000
    private static let realtimeSampleRate = 24_000
    private static let bytesPerSecond24k = realtimeSampleRate * 2 // 48,000 B/s
    private static let commitMinPCMBytes = bytesPerSecond24k / 10 // 100 ms @ 24 kHz mono PCM16
    /// Proactive soft-commit thresholds for OpenAI Realtime so long monologues
    /// still stream periodically without slicing normal 5–14s sentences mid-phrase.
    private static let softCommitDipMinBytes = bytesPerSecond24k * 9 // 9.0 s
    private static let softCommitHardMaxBytes = bytesPerSecond24k * 15 // 15.0 s
    private static let finishTimeoutNs: UInt64 = 3_500_000_000 // 3.5 s ceiling

    private let mode: ProtocolMode
    private let url: URL
    private let apiKey: String
    private let model: String
    private let language: String?
    private let languageHints: [String]
    private let prompt: String?
    private let contextPrompt: String?
    private let dictionaryTerms: [String]
    private let taskID: String
    private let urlSession: URLSession
    private let onPartial: @Sendable (String, Bool) -> Void

    private let lock = NSLock()
    private var task: URLSessionWebSocketTask?
    private var receiveTask: Task<Void, Never>?
    private var startedAt = ContinuousClock.now
    private var wsConnectMs = -1
    private var ready = false
    private var closed = false
    private var failedReason: String?

    // Pending 16 kHz PCM16 chunks captured before WebSocket handshake finished.
    private var pendingChunks: [Data] = []
    /// Strict FIFO outgoing frame queue so `ws.send` never races an end-of-stream
    /// empty frame ("") ahead of buffered binary PCM audio chunks on flaky mobile networks.
    private var outgoingQueue: [(URLSessionWebSocketTask.Message, (@Sendable (Error?) -> Void)?)] = []
    private var outgoingHead = 0
    private var isSendingFrame = false
    private var readyWaiters: [CheckedContinuation<Void, Never>] = []
    private var readyTimeoutTask: Task<Void, Never>?
    private var aliyunSessionUpdateSent = false
    private var aliyunCreatedFallbackTask: Task<Void, Never>?
    private var uncommittedPCMBytes = 0
    private var softCommitInFlight = false

    // Live causal gain tracker (lifts quiet -45 dBFS WebKit mic safely without boosting noise).
    private var floorEstimateDB: Double = -62.0
    private var speechEstimateDB: Double = -32.0
    private var currentGainDB: Double = 14.0

    // Server VAD / commit item tracking (ordered, commit-race safe, O(1) incremental prefix).
    private var itemOrder: [String] = []
    private var itemIndexByID: [String: Int] = [:]
    private var completed: [String: String] = [:]
    private var deltas: [String: String] = [:]
    private var committedPrefix: String = ""
    private var committedFrontier: Int = 0
    // Soniox incremental token state (final tokens are immutable once confirmed).
    private var sonioxSettled = ""
    private var sonioxProvisional = ""
    private var sonioxTurns = 0
    private var finishing = false
    private var commitPending = false
    private var awaitingItemID: String?
    private var finishContinuation: CheckedContinuation<FinishOutcome, Never>?
    private var finishTimeoutTask: Task<Void, Never>?

    public static func supports(config: ExperimentalKeyboardMicConfig, apiKey: String) -> Bool {
        resolveTarget(config: config, apiKey: apiKey) != nil
    }

    private static func resolveTarget(
        config: ExperimentalKeyboardMicConfig,
        apiKey: String
    ) -> (mode: ProtocolMode, url: URL, model: String)? {
        guard config.liveStreamingEnabled,
              !apiKey.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            return nil
        }
        if let plan = config.asrPlan {
            switch plan.transport {
            case "ws_soniox":
                guard plan.stream, let wsURL = URL(string: plan.endpoint) else { return nil }
                return (.sonioxRealtime, wsURL, plan.model)
            case "ws_aliyun_realtime":
                guard plan.stream,
                      SpeechModelCompatibility.isSupportedSpeechModel(plan.model, forProvider: "aliyun"),
                      let wsURL = URL(string: plan.endpoint) else { return nil }
                return (.aliyunRealtime, wsURL, plan.model)
            case "ws_aliyun_inference":
                guard plan.stream,
                      SpeechModelCompatibility.isSupportedSpeechModel(plan.model, forProvider: "aliyun"),
                      let wsURL = URL(string: plan.endpoint) else { return nil }
                return (.aliyunInference, wsURL, plan.model)
            case "http_multipart":
                guard let rt = plan.realtimeURL, !rt.isEmpty, let wsURL = URL(string: rt) else { return nil }
                return (.openaiRealtime, wsURL, plan.model)
            default:
                return nil
            }
        }
        let preset = config.speechPreset.lowercased()
        if preset == "soniox" {
            let model = config.speechModel.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                ? "stt-rt-v6"
                : config.speechModel.trimmingCharacters(in: .whitespacesAndNewlines)
            let rawEP = config.speechEndpoint.trimmingCharacters(in: .whitespacesAndNewlines)
            guard let base = URL(string: rawEP.isEmpty ? "wss://stt-rt.soniox.com/transcribe-websocket" : rawEP),
                  var comps = URLComponents(url: base, resolvingAgainstBaseURL: false) else {
                return nil
            }
            if comps.host == nil || comps.host?.isEmpty == true {
                comps.host = "stt-rt.soniox.com"
            }
            comps.scheme = (comps.scheme?.lowercased() == "http" || comps.scheme?.lowercased() == "ws") ? "ws" : "wss"
            if comps.path.isEmpty || comps.path == "/" {
                comps.path = "/transcribe-websocket"
            }
            guard let wsURL = comps.url else { return nil }
            return (.sonioxRealtime, wsURL, model)
        }
        if preset == "aliyun" {
            let model = config.speechModel.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                ? "fun-asr-realtime"
                : config.speechModel.trimmingCharacters(in: .whitespacesAndNewlines)
            guard SpeechModelCompatibility.isSupportedSpeechModel(model, forProvider: "aliyun") else {
                return nil
            }
            let lowerModel = model.lowercased()
            // Non-realtime Qwen3 ASR models (e.g. qwen3-asr-flash) use HTTP /compatible-mode/v1/chat/completions
            // with native system context rather than DashScope's WebSocket inference/realtime APIs.
            if lowerModel.hasPrefix("qwen3-asr-flash") && !lowerModel.contains("realtime") {
                return nil
            }
            let isRealtime = lowerModel.hasPrefix("qwen3-asr-flash-realtime")
            let rawEP = config.speechEndpoint.trimmingCharacters(in: .whitespacesAndNewlines)
            let base = URL(string: rawEP.isEmpty ? "wss://dashscope.aliyuncs.com" : rawEP)
            guard let base, var comps = URLComponents(url: base, resolvingAgainstBaseURL: false) else {
                return nil
            }
            if comps.host == nil || comps.host?.isEmpty == true {
                comps.host = "dashscope.aliyuncs.com"
            }
            comps.scheme = (comps.scheme?.lowercased() == "http" || comps.scheme?.lowercased() == "ws") ? "ws" : "wss"
            if isRealtime {
                comps.path = "/api-ws/v1/realtime"
                comps.queryItems = [URLQueryItem(name: "model", value: model)]
                guard let wsURL = comps.url else { return nil }
                return (.aliyunRealtime, wsURL, model)
            } else {
                comps.path = "/api-ws/v1/inference"
                comps.query = nil
                guard let wsURL = comps.url else { return nil }
                return (.aliyunInference, wsURL, model)
            }
        }

        guard let endpoint = URL(string: config.speechEndpoint),
              endpoint.host?.lowercased() == "api.openai.com",
              var comps = URLComponents(url: endpoint, resolvingAgainstBaseURL: false) else {
            return nil
        }
        let model = config.speechModel.isEmpty ? "gpt-4o-mini-transcribe" : config.speechModel
        switch model {
        case "gpt-4o-mini-transcribe", "gpt-4o-transcribe", "whisper-1":
            break
        default:
            return nil
        }
        comps.scheme = (comps.scheme?.lowercased() == "http") ? "ws" : "wss"
        comps.path = "/v1/realtime"
        comps.query = "intent=transcription"
        guard let wsURL = comps.url else { return nil }
        return (.openaiRealtime, wsURL, model)
    }

    private static func compactNotesForPrompt(_ raw: String, maxChars: Int) -> String {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return "" }
        var pieces: [String] = []
        for rawLine in trimmed.split(whereSeparator: \.isNewline) {
            var line = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
            if line.isEmpty { continue }
            let tableCheck = line.replacingOccurrences(of: "|", with: "")
                .replacingOccurrences(of: "-", with: "")
                .replacingOccurrences(of: ":", with: "")
                .trimmingCharacters(in: .whitespacesAndNewlines)
            if tableCheck.isEmpty { continue }
            while line.hasPrefix("#") { line.removeFirst() }
            line = line.replacingOccurrences(of: "|", with: " ")
            let collapsed = line.split(whereSeparator: \.isWhitespace).joined(separator: " ")
            if !collapsed.isEmpty { pieces.append(collapsed) }
        }
        let joined = pieces.joined(separator: "; ")
        return joined.count <= maxChars ? joined : String(joined.prefix(maxChars))
    }

    public convenience init?(
        config: ExperimentalKeyboardMicConfig,
        apiKey: String,
        urlSession: URLSession = .shared,
        onPartial: @escaping @Sendable (String, Bool) -> Void
    ) {
        self.init(config: config, apiKey: apiKey, overrideURL: nil, urlSession: urlSession, onPartial: onPartial)
    }

    init?(
        config: ExperimentalKeyboardMicConfig,
        apiKey: String,
        overrideURL: URL?,
        urlSession: URLSession = .shared,
        onPartial: @escaping @Sendable (String, Bool) -> Void
    ) {
        guard let resolved = Self.resolveTarget(config: config, apiKey: apiKey) else {
            return nil
        }
        self.mode = resolved.mode
        self.url = overrideURL ?? resolved.url
        self.apiKey = apiKey
        self.model = resolved.model
        self.urlSession = urlSession
        let plan = config.asrPlan
        if let planTerms = plan?.context?.terms, !planTerms.isEmpty {
            self.dictionaryTerms = planTerms
        } else {
            self.dictionaryTerms = config.dictionaryTerms
        }
        self.taskID = UUID().uuidString.replacingOccurrences(of: "-", with: "").lowercased()
        let allowThreeLetterLang = (resolved.mode == .aliyunInference || resolved.mode == .aliyunRealtime)
        if let lang = config.speechLanguage, !lang.isEmpty {
            let trimmed = lang.trimmingCharacters(in: .whitespacesAndNewlines)
            let iso = (trimmed.split(whereSeparator: { $0 == "-" || $0 == "_" }).first.map(String.init) ?? trimmed).lowercased()
            if iso.count == 2 || (allowThreeLetterLang && iso.count == 3) {
                self.language = iso
            } else {
                self.language = nil
            }
        } else if let planLang = plan?.languageHints?.first, !planLang.isEmpty {
            self.language = planLang.lowercased()
        } else {
            self.language = nil
        }
        if let planHints = plan?.languageHints, !planHints.isEmpty {
            self.languageHints = planHints
        } else {
            self.languageHints = config.resolvedLanguageHints
        }
        let compactNotes = Self.compactNotesForPrompt(config.dictionaryNotes, maxChars: 360)
        if let planText = plan?.context?.text?.trimmingCharacters(in: .whitespacesAndNewlines), !planText.isEmpty {
            self.contextPrompt = planText
        } else if let planPrompt = plan?.prompt?.trimmingCharacters(in: .whitespacesAndNewlines), !planPrompt.isEmpty {
            self.contextPrompt = planPrompt
        } else if !compactNotes.isEmpty {
            self.contextPrompt = compactNotes
        } else {
            self.contextPrompt = nil
        }
        if let planPrompt = plan?.prompt?.trimmingCharacters(in: .whitespacesAndNewlines), !planPrompt.isEmpty {
            self.prompt = String(planPrompt.prefix(600))
        } else if let planCtxText = plan?.context?.text?.trimmingCharacters(in: .whitespacesAndNewlines), !planCtxText.isEmpty {
            self.prompt = String(planCtxText.prefix(600))
        } else {
            var promptParts: [String] = []
            if self.language == nil {
                if config.mainLanguage.lowercased().hasPrefix("zh") {
                    promptParts.append("使用简体中文记录，保留口述中的英文专有名词。")
                } else {
                    promptParts.append("Transcribe accurately in English.")
                }
            }
            if !self.dictionaryTerms.isEmpty {
                promptParts.append(self.dictionaryTerms.joined(separator: ", "))
            }
            if !compactNotes.isEmpty {
                promptParts.append(compactNotes)
            }
            self.prompt = promptParts.isEmpty ? nil : String(promptParts.joined(separator: " ").prefix(600))
        }
        self.onPartial = onPartial
    }

    public var protocolMode: ProtocolMode { mode }

    public var latestText: String {
        lock.withLock { joinedLocked() }
    }

    public func start() {
        let ws: URLSessionWebSocketTask? = lock.withLock {
            guard !closed, task == nil else { return nil }
            startedAt = ContinuousClock.now
            var req = URLRequest(url: url, timeoutInterval: 10)
            req.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization")
            if mode == .aliyunRealtime {
                req.setValue("realtime=v1", forHTTPHeaderField: "OpenAI-Beta")
            }
            let socket = urlSession.webSocketTask(with: req)
            task = socket
            return socket
        }
        // Perform resume, initial handshake (which may call enqueueFrame / markFailed
        // and acquire `lock`), and receive-loop launch strictly OUTSIDE `lock.withLock`
        // so non-reentrant NSLock can NEVER self-deadlock on the main thread.
        guard let ws else { return }
        ws.resume()
        sendInitialHandshake(ws)
        let recv: Task<Void, Never> = Task.detached(priority: .userInitiated) { [weak self] in
            await self?.receiveLoop(ws)
        }
        let shouldCancelRecv: Bool = lock.withLock {
            if closed || task !== ws {
                return true
            }
            receiveTask = recv
            return false
        }
        if shouldCancelRecv {
            recv.cancel()
        }
    }

    public func append(pcm16: Data) {
        guard pcm16.count >= 2 else { return }
        let shouldKick: Bool = lock.withLock {
            guard !closed, failedReason == nil, !finishing else { return false }
            if !ready || task == nil {
                pendingChunks.append(pcm16)
                return false
            }
            return enqueuePCMChunkLocked(pcm16)
        }
        if shouldKick {
            drainNextFrame()
        }
    }

    public func finish(trailingPCM: Data) async -> FinishOutcome {
        if !trailingPCM.isEmpty {
            append(pcm16: trailingPCM)
        }
        // Give a briefly-in-flight handshake up to 250 ms to connect, waking immediately on ready/fail/close.
        await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
            let shouldWait: Bool = lock.withLock {
                if ready || closed || failedReason != nil {
                    return false
                }
                readyWaiters.append(cont)
                if readyTimeoutTask == nil {
                    readyTimeoutTask = Task.detached(priority: .userInitiated) { [weak self] in
                        try? await Task.sleep(nanoseconds: 250_000_000)
                        self?.wakeReadyWaiters()
                    }
                }
                return true
            }
            if !shouldWait {
                cont.resume()
            }
        }

        return await withCheckedContinuation { continuation in
            let (action, shouldKick): (FinishAction, Bool) = lock.withLock {
                if closed {
                    let text = joinedLocked()
                    return (.resolve(FinishOutcome(
                        text: text.isEmpty ? nil : text,
                        wsConnectMs: wsConnectMs,
                        completedTurns: completed.count,
                        fallbackReason: text.isEmpty ? (failedReason ?? "closed") : nil
                    )), false)
                }
                if let reason = failedReason {
                    let text = joinedLocked()
                    return (.resolve(FinishOutcome(
                        text: text.isEmpty ? nil : text,
                        wsConnectMs: wsConnectMs,
                        completedTurns: completed.count,
                        fallbackReason: text.isEmpty ? reason : nil
                    )), false)
                }
                guard ready, task != nil else {
                    return (.resolve(FinishOutcome(
                        text: nil,
                        wsConnectMs: wsConnectMs,
                        completedTurns: completed.count,
                        fallbackReason: "not_ready"
                    )), false)
                }
                finishing = true
                var kick = false
                if mode == .openaiRealtime {
                    // Pad short trailing speech (1–99 ms) with silence so OpenAI accepts
                    // `input_audio_buffer.commit` instead of dropping the final syllable.
                    let padBytes: Int
                    if uncommittedPCMBytes > 0 && uncommittedPCMBytes < Self.commitMinPCMBytes {
                        padBytes = (Self.commitMinPCMBytes - uncommittedPCMBytes) + 960
                    } else {
                        padBytes = 0
                    }
                    let needCommit = uncommittedPCMBytes > 0
                    let hasText = !joinedLocked().isEmpty
                    let allDone = allItemsCompletedLocked()
                    if !needCommit && hasText && allDone {
                        let text = joinedLocked()
                        return (.resolve(FinishOutcome(
                            text: text,
                            wsConnectMs: wsConnectMs,
                            completedTurns: completed.count,
                            fallbackReason: nil
                        )), false)
                    }
                    if !needCommit && !hasText && itemOrder.isEmpty {
                        return (.resolve(FinishOutcome(
                            text: nil,
                            wsConnectMs: wsConnectMs,
                            completedTurns: 0,
                            fallbackReason: "no_audio_sent"
                        )), false)
                    }
                    if padBytes > 0 {
                        let silenceB64 = Data(count: padBytes).base64EncodedString()
                        kick = enqueueFrameLocked(.string("{\"type\":\"input_audio_buffer.append\",\"audio\":\"\(silenceB64)\"}")) || kick
                    }
                    if needCommit {
                        commitPending = true
                        kick = enqueueFrameLocked(.string("{\"type\":\"input_audio_buffer.commit\"}")) { [weak self] err in
                            if let err {
                                self?.completeFinishIfWaiting(fallbackReason: "commit_send:\(err.localizedDescription)")
                            }
                        } || kick
                    }
                    finishContinuation = continuation
                    return (.wait, kick)
                } else {
                    // Atomically enqueue end-of-audio directly behind all already-enqueued
                    // backlog & live PCM frames so short sentences can NEVER send "" before audio.
                    switch mode {
                    case .sonioxRealtime:
                        kick = enqueueFrameLocked(.string("")) { [weak self] err in
                            if let err {
                                self?.completeFinishIfWaiting(fallbackReason: "finish_send:\(err.localizedDescription)")
                            }
                        } || kick
                    case .aliyunRealtime:
                        let finishMsg = "{\"event_id\":\"ev_\(UUID().uuidString.prefix(12))\",\"type\":\"session.finish\"}"
                        kick = enqueueFrameLocked(.string(finishMsg)) { [weak self] err in
                            if let err {
                                self?.completeFinishIfWaiting(fallbackReason: "finish_send:\(err.localizedDescription)")
                            }
                        } || kick
                    case .aliyunInference:
                        let finishMsg = "{\"header\":{\"action\":\"finish-task\",\"task_id\":\"\(taskID)\",\"streaming\":\"duplex\"},\"payload\":{\"input\":{}}}"
                        kick = enqueueFrameLocked(.string(finishMsg)) { [weak self] err in
                            if let err {
                                self?.completeFinishIfWaiting(fallbackReason: "finish_send:\(err.localizedDescription)")
                            }
                        } || kick
                    case .openaiRealtime:
                        break
                    }
                    finishContinuation = continuation
                    return (.wait, kick)
                }
            }

            if shouldKick {
                drainNextFrame()
            }

            switch action {
            case .resolve(let outcome):
                closeInternal(reason: "finish_immediate")
                continuation.resume(returning: outcome)
            case .wait:
                let timeout = Task.detached { [weak self] in
                    try? await Task.sleep(nanoseconds: Self.finishTimeoutNs)
                    guard !Task.isCancelled else { return }
                    self?.completeFinishIfWaiting(fallbackReason: "finish_timeout")
                }
                lock.withLock { finishTimeoutTask = timeout }
            }
        }
    }

    public func cancel() {
        completeFinishIfWaiting(fallbackReason: "cancelled")
        closeInternal(reason: "cancel")
    }

    // MARK: - Internals

    private enum FinishAction {
        case resolve(FinishOutcome)
        case wait
    }

    private struct SessionUpdateMessage: Encodable {
        struct Session: Encodable {
            struct Audio: Encodable {
                struct Input: Encodable {
                    struct Format: Encodable {
                        let type: String
                        let rate: Int
                    }
                    struct NoiseReduction: Encodable {
                        let type: String
                    }
                    struct Transcription: Encodable {
                        let model: String
                        let language: String?
                        let prompt: String?
                    }
                    struct TurnDetection: Encodable {
                        let type: String
                        let threshold: Decimal
                        let prefix_padding_ms: Int
                        let silence_duration_ms: Int
                    }
                    let format: Format
                    let noise_reduction: NoiseReduction
                    let transcription: Transcription
                    let turn_detection: TurnDetection
                }
                let input: Input
            }
            let type: String
            let audio: Audio
        }
        let type: String
        let session: Session
    }

    private struct AliyunRealtimeUpdate: Encodable {
        struct Session: Encodable {
            struct Transcription: Encodable { let language: String }
            struct TurnDetection: Encodable {
                let type: String
                let threshold: Decimal
                let silence_duration_ms: Int
            }
            let modalities: [String]
            let input_audio_format: String
            let sample_rate: Int
            let input_audio_transcription: Transcription?
            let turn_detection: TurnDetection
        }
        let event_id: String
        let type: String
        let session: Session
    }

    private struct AliyunInferenceRunTask: Encodable {
        struct Header: Encodable {
            let action: String
            let task_id: String
            let streaming: String
        }
        struct Payload: Encodable {
            struct Parameters: Encodable {
                let format: String
                let sample_rate: Int
                let language_hints: [String]?
                let vocabulary: [String: Int]?
            }
            struct Input: Encodable {
                struct Message: Encodable {
                    struct Content: Encodable {
                        let type: String
                        let text: String
                    }
                    let role: String
                    let content: [Content]
                }
                let context: [Message]?
            }
            let task_group: String
            let task: String
            let function: String
            let model: String
            let parameters: Parameters
            let input: Input
        }
        let header: Header
        let payload: Payload
    }

    private struct SonioxStartConfig: Encodable {
        struct Context: Encodable {
            let terms: [String]?
            let text: String?
        }
        let model: String
        let audio_format: String
        let sample_rate: Int
        let num_channels: Int
        let language_hints: [String]?
        let language_hints_strict: Bool?
        let context: Context?
        let enable_endpoint_detection: Bool
    }

    /// Builds the exact initial WebSocket handshake JSON frame sent on connect.
    /// Shared between production `sendInitialHandshake` and unit tests so wire format never drifts.
    internal func buildInitialHandshakeJSONForTesting() -> String? {
        switch mode {
        case .openaiRealtime:
            // Matches Go `internal/asr/openai/realtime.go` (threshold 0.45, prefix 250ms, silence 450ms).
            // Decimal + JSONEncoder emits exact "0.45" rather than NSJSONSerialization's 17-digit Double.
            let message = SessionUpdateMessage(
                type: "session.update",
                session: .init(
                    type: "transcription",
                    audio: .init(
                        input: .init(
                            format: .init(type: "audio/pcm", rate: Self.realtimeSampleRate),
                            noise_reduction: .init(type: "near_field"),
                            transcription: .init(model: model, language: language, prompt: prompt),
                            turn_detection: .init(
                                type: "server_vad",
                                threshold: Decimal(sign: .plus, exponent: -2, significand: 45),
                                prefix_padding_ms: 250,
                                silence_duration_ms: 450
                            )
                        )
                    )
                )
            )
            guard let data = try? JSONEncoder().encode(message) else { return nil }
            return String(data: data, encoding: .utf8)

        case .sonioxRealtime:
            let terms = dictionaryTerms.map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }.filter { !$0.isEmpty }
            let ctxText = prompt?.trimmingCharacters(in: .whitespacesAndNewlines)
            let hasText = ctxText.map { !$0.isEmpty } ?? false
            let ctx: SonioxStartConfig.Context? = (!terms.isEmpty || hasText)
                ? .init(terms: terms.isEmpty ? nil : terms, text: hasText ? ctxText : nil)
                : nil
            let hints = languageHints.isEmpty ? language.map { [$0] } : languageHints
            let msg = SonioxStartConfig(
                model: model,
                audio_format: "pcm_s16le",
                sample_rate: Self.inputSampleRate,
                num_channels: 1,
                language_hints: hints,
                language_hints_strict: (hints?.isEmpty == false) ? true : nil,
                context: ctx,
                enable_endpoint_detection: true
            )
            guard let data = try? JSONEncoder().encode(msg) else { return nil }
            return String(data: data, encoding: .utf8)

        case .aliyunRealtime:
            // Matches Go `internal/asr/aliyun/realtime.go` (threshold 0.35, silence_duration_ms 800, preserves yue/fil).
            let msg = AliyunRealtimeUpdate(
                event_id: "ev_\(UUID().uuidString.prefix(12))",
                type: "session.update",
                session: .init(
                    modalities: ["text"],
                    input_audio_format: "pcm",
                    sample_rate: Self.inputSampleRate,
                    input_audio_transcription: language.map { .init(language: $0) },
                    turn_detection: .init(
                        type: "server_vad",
                        threshold: Decimal(sign: .plus, exponent: -2, significand: 35),
                        silence_duration_ms: 800
                    )
                )
            )
            guard let data = try? JSONEncoder().encode(msg) else { return nil }
            return String(data: data, encoding: .utf8)

        case .aliyunInference:
            // Matches Go `internal/asr/aliyun/inference.go` (vocabulary weight 4, max 500; input.context <= 400 chars).
            let lowerModel = model.lowercased()
            let supportsVocabulary = lowerModel.hasPrefix("qwen-audio-") && lowerModel.contains("-asr-flash-streaming")
            let supportsContext = supportsVocabulary
                || lowerModel == "fun-asr-realtime"
                || lowerModel == "fun-asr-realtime-2025-11-07"

            var vocabMap: [String: Int]? = nil
            if supportsVocabulary {
                var v: [String: Int] = [:]
                for raw in dictionaryTerms {
                    let t = raw.trimmingCharacters(in: .whitespacesAndNewlines)
                    if t.isEmpty || v[t] != nil { continue }
                    if v.count >= 500 { break }
                    v[t] = 4
                }
                if !v.isEmpty { vocabMap = v }
            }

            var contextMessages: [AliyunInferenceRunTask.Payload.Input.Message]? = nil
            if supportsContext {
                var lines: [String] = []
                if !supportsVocabulary {
                    var seen: Set<String> = []
                    for raw in dictionaryTerms {
                        let t = raw.trimmingCharacters(in: .whitespacesAndNewlines)
                        if !t.isEmpty, seen.insert(t).inserted {
                            lines.append(t)
                        }
                    }
                }
                if let p = contextPrompt?.trimmingCharacters(in: .whitespacesAndNewlines), !p.isEmpty {
                    lines.append(p)
                }
                let joined = lines.joined(separator: "\n")
                if !joined.isEmpty {
                    let clipped = joined.count <= 400 ? joined : String(joined.prefix(400))
                    contextMessages = [.init(role: "user", content: [.init(type: "input_text", text: clipped)])]
                }
            }

            let hints: [String]? = language.map { [$0] }
            let msg = AliyunInferenceRunTask(
                header: .init(action: "run-task", task_id: taskID, streaming: "duplex"),
                payload: .init(
                    task_group: "audio",
                    task: "asr",
                    function: "recognition",
                    model: model,
                    parameters: .init(
                        format: "pcm",
                        sample_rate: Self.inputSampleRate,
                        language_hints: hints,
                        vocabulary: vocabMap
                    ),
                    input: .init(context: contextMessages)
                )
            )
            guard let data = try? JSONEncoder().encode(msg) else { return nil }
            return String(data: data, encoding: .utf8)
        }
    }

    private func sendInitialHandshake(_ ws: URLSessionWebSocketTask) {
        guard let json = buildInitialHandshakeJSONForTesting() else {
            markFailed("marshal_init")
            return
        }
        switch mode {
        case .openaiRealtime, .sonioxRealtime:
            enqueueFrame(.string(json)) { [weak self] err in
                guard let self else { return }
                if let err {
                    self.markFailed("init_send:\(err.localizedDescription)")
                    return
                }
                self.markReadyAndFlush(ws)
            }
        case .aliyunRealtime:
            let fallback = Task.detached(priority: .userInitiated) { [weak self] in
                try? await Task.sleep(nanoseconds: 1_500_000_000)
                guard !Task.isCancelled else { return }
                self?.sendAliyunSessionUpdateOnce(ws)
            }
            let cancelNow: Bool = lock.withLock {
                if closed || aliyunSessionUpdateSent {
                    return true
                }
                aliyunCreatedFallbackTask?.cancel()
                aliyunCreatedFallbackTask = fallback
                return false
            }
            if cancelNow {
                fallback.cancel()
            }
        case .aliyunInference:
            enqueueFrame(.string(json)) { [weak self] err in
                if let err { self?.markFailed("init_send:\(err.localizedDescription)") }
            }
        }
    }

    private func sendAliyunSessionUpdateOnce(_ ws: URLSessionWebSocketTask) {
        let (shouldSend, fallbackToCancel): (Bool, Task<Void, Never>?) = lock.withLock {
            guard !closed, task === ws, !aliyunSessionUpdateSent else { return (false, nil) }
            aliyunSessionUpdateSent = true
            let t = aliyunCreatedFallbackTask
            aliyunCreatedFallbackTask = nil
            return (true, t)
        }
        fallbackToCancel?.cancel()
        guard shouldSend else { return }
        guard let json = buildInitialHandshakeJSONForTesting() else {
            markFailed("marshal_init")
            return
        }
        enqueueFrame(.string(json)) { [weak self] err in
            if let err { self?.markFailed("init_send:\(err.localizedDescription)") }
        }
    }

    private func markReadyAndFlush(_ ws: URLSessionWebSocketTask) {
        let shouldKick: Bool = lock.withLock {
            guard !closed, !ready, task === ws else { return false }
            ready = true
            wsConnectMs = Self.elapsedMs(since: startedAt)
            let backlog = pendingChunks
            pendingChunks.removeAll(keepingCapacity: false)
            var kick = false
            for chunk in backlog {
                kick = enqueuePCMChunkLocked(chunk) || kick
            }
            return kick
        }
        if shouldKick {
            drainNextFrame()
        }
        wakeReadyWaiters()
    }

    private func wakeReadyWaiters() {
        let (waiters, timer): ([CheckedContinuation<Void, Never>], Task<Void, Never>?) = lock.withLock {
            let w = readyWaiters
            readyWaiters.removeAll(keepingCapacity: false)
            let t = readyTimeoutTask
            readyTimeoutTask = nil
            return (w, t)
        }
        timer?.cancel()
        for waiter in waiters {
            waiter.resume()
        }
    }

    /// Finalized transcript assembled strictly from completed turns using the EXACT
    /// same CJK/Latin boundary rules as `joinedLocked()` so `SMART_INC v2` prefix
    /// matching never misses due to spurious inter-clause spaces.
    public var completedText: String {
        lock.withLock {
            if mode == .sonioxRealtime {
                return sonioxSettled.trimmingCharacters(in: .whitespacesAndNewlines)
            }
            if committedFrontier == itemOrder.count {
                return committedPrefix
            }
            var out = committedPrefix
            for i in committedFrontier..<itemOrder.count {
                let id = itemOrder[i]
                if let done = completed[id]?.trimmingCharacters(in: .whitespacesAndNewlines), !done.isEmpty {
                    Self.appendSegment(done, to: &out)
                }
            }
            return out
        }
    }

    private func enqueuePCMChunkLocked(_ pcm16: Data) -> Bool {
        switch mode {
        case .aliyunInference, .sonioxRealtime:
            let gained = applyCausalGainLocked(pcm16).0
            guard !gained.isEmpty else { return false }
            return enqueueFrameLocked(.data(gained)) { [weak self] err in
                if let err { self?.markFailed("append_send:\(err.localizedDescription)") }
            }
        case .aliyunRealtime:
            let gained = applyCausalGainLocked(pcm16).0
            guard !gained.isEmpty else { return false }
            let b64 = gained.base64EncodedString()
            let msg = "{\"event_id\":\"ev_\(UUID().uuidString.prefix(12))\",\"type\":\"input_audio_buffer.append\",\"audio\":\"\(b64)\"}"
            return enqueueFrameLocked(.string(msg)) { [weak self] err in
                if let err { self?.markFailed("append_send:\(err.localizedDescription)") }
            }
        case .openaiRealtime:
            let (gained, chunkRMSDB) = applyCausalGainLocked(pcm16)
            let boostedAndResampled = Self.resample16kTo24k(gained)
            guard !boostedAndResampled.isEmpty else { return false }
            let b64 = boostedAndResampled.base64EncodedString()
            let msg = "{\"type\":\"input_audio_buffer.append\",\"audio\":\"\(b64)\"}"
            var kick = enqueueFrameLocked(.string(msg)) { [weak self] err in
                if let err {
                    self?.markFailed("append_send:\(err.localizedDescription)")
                }
            }
            uncommittedPCMBytes += boostedAndResampled.count
            if !finishing, !softCommitInFlight {
                let isDip = chunkRMSDB <= floorEstimateDB + 6.0 || chunkRMSDB <= speechEstimateDB - 10.0
                if (uncommittedPCMBytes >= Self.softCommitDipMinBytes && isDip)
                    || uncommittedPCMBytes >= Self.softCommitHardMaxBytes {
                    softCommitInFlight = true
                    uncommittedPCMBytes = 0
                    kick = enqueueFrameLocked(.string("{\"type\":\"input_audio_buffer.commit\"}")) { [weak self] err in
                        if err != nil {
                            self?.lock.withLock { self?.softCommitInFlight = false }
                        }
                    } || kick
                }
            }
            return kick
        }
    }

    /// Gently normalizes quiet iPhone WebKit captures (-45 dBFS) toward -24 dBFS so
    /// OpenAI `server_vad` detects soft speech reliably while never boosting loud noise
    /// floors (>= -40 dBFS) or clipping peaks (-3 dBFS ceiling).
    private func applyCausalGainLocked(_ pcm16: Data) -> (Data, Double) {
        let count = pcm16.count / 2
        guard count > 0 else { return (pcm16, -100.0) }
        var sumSq = 0.0
        var maxAbs = 0.0
        pcm16.withUnsafeBytes { raw in
            let ptr = raw.bindMemory(to: Int16.self)
            for i in 0..<count {
                let v = Double(Int16(littleEndian: ptr[i])) / 32768.0
                sumSq += v * v
                let a = abs(v)
                if a > maxAbs { maxAbs = a }
            }
        }
        guard maxAbs > 1e-6 else { return (pcm16, -100.0) }
        let rmsDB = max(20.0 * log10(sqrt(sumSq / Double(count))), -100.0)
        let peakDB = 20.0 * log10(maxAbs)

        // Asymmetric floor tracker: drops fast on quiet pauses, rises very slowly on speech.
        if rmsDB < floorEstimateDB {
            floorEstimateDB = floorEstimateDB * 0.5 + rmsDB * 0.5
        } else {
            floorEstimateDB = floorEstimateDB * 0.96 + rmsDB * 0.04
        }
        if rmsDB > floorEstimateDB + 8.0 {
            speechEstimateDB = speechEstimateDB * 0.85 + rmsDB * 0.15
        }

        let targetGainDB: Double
        if floorEstimateDB >= -40.0 {
            targetGainDB = 0.0
        } else {
            let floorBudget = max(0.0, -38.0 - floorEstimateDB)
            let desired = max(0.0, -24.0 - rmsDB)
            targetGainDB = min(16.0, min(floorBudget, desired))
        }
        // Smooth gain slew so speech envelope stays natural for VAD.
        let alpha = targetGainDB < currentGainDB ? 0.5 : 0.25
        currentGainDB = currentGainDB * (1.0 - alpha) + targetGainDB * alpha

        // Instant peak ceiling protection (-3 dBFS) so loud syllables never clip.
        let peakBudget = max(0.0, -3.0 - peakDB)
        let appliedDB = min(currentGainDB, peakBudget)
        guard appliedDB >= 0.5 else { return (pcm16, rmsDB) }

        let linear = pow(10.0, appliedDB / 20.0)
        var out = Data(count: count * 2)
        pcm16.withUnsafeBytes { rawIn in
            out.withUnsafeMutableBytes { rawOut in
                let src = rawIn.bindMemory(to: Int16.self)
                let dst = rawOut.bindMemory(to: Int16.self)
                for i in 0..<count {
                    let scaled = (Double(Int16(littleEndian: src[i])) * linear).rounded()
                    let clamped = max(-32768.0, min(32767.0, scaled))
                    dst[i] = Int16(clamped).littleEndian
                }
            }
        }
        return (out, rmsDB)
    }

    public static func resample16kTo24k(_ pcm16: Data) -> Data {
        let nIn = pcm16.count / 2
        guard nIn > 0 else { return Data() }
        let nOut = (nIn * realtimeSampleRate) / inputSampleRate
        guard nOut > 0 else { return Data() }
        var out = Data(count: nOut * 2)
        let step = Double(inputSampleRate) / Double(realtimeSampleRate)
        pcm16.withUnsafeBytes { rawIn in
            out.withUnsafeMutableBytes { rawOut in
                let src = rawIn.bindMemory(to: Int16.self)
                let dst = rawOut.bindMemory(to: Int16.self)
                for i in 0..<nOut {
                    let pos = Double(i) * step
                    let idx = Int(pos)
                    let frac = pos - Double(idx)
                    let s0 = Double(Int16(littleEndian: src[idx]))
                    let s1 = (idx + 1 < nIn) ? Double(Int16(littleEndian: src[idx + 1])) : s0
                    let v = max(-32768.0, min(32767.0, (s0 + (s1 - s0) * frac).rounded()))
                    dst[i] = Int16(v).littleEndian
                }
            }
        }
        return out
    }

    private func receiveLoop(_ ws: URLSessionWebSocketTask) async {
        while !Task.isCancelled {
            do {
                let message = try await ws.receive()
                let data: Data
                switch message {
                case .string(let s):
                    data = Data(s.utf8)
                case .data(let d):
                    data = d
                @unknown default:
                    continue
                }
                handleServerEvent(data)
            } catch {
                let keepText = (mode == .aliyunRealtime || mode == .aliyunInference)
                    && lock.withLock { finishing && !joinedLocked().isEmpty }
                if keepText {
                    completeFinishIfWaiting(fallbackReason: nil)
                    return
                }
                markFailed("recv:\(error.localizedDescription)")
                return
            }
        }
    }

    private struct ServerEvent: Decodable {
        struct ErrBody: Decodable {
            let code: String?
            let message: String?
        }
        let type: String?
        let item_id: String?
        let delta: String?
        let text: String?
        let stash: String?
        let transcript: String?
        let error: ErrBody?
    }

    private struct AliyunInferenceEvent: Decodable {
        struct Header: Decodable {
            let event: String?
            let error_code: String?
            let error_message: String?
        }
        struct Payload: Decodable {
            struct Output: Decodable {
                struct Sentence: Decodable {
                    let sentence_id: Int?
                    let text: String?
                    let sentence_end: Bool?
                    let heartbeat: Bool?
                }
                let sentence: Sentence?
            }
            let output: Output?
        }
        let header: Header?
        let payload: Payload?
    }

    private struct SonioxServerMessage: Decodable {
        struct Token: Decodable {
            let text: String?
            let is_final: Bool?
        }
        let tokens: [Token]?
        let finished: Bool?
        let error_code: Int?
        let error_type: String?
        let error_message: String?
    }

    /// Feeds a raw server JSON frame into the state machine (for deterministic unit/perf tests).
    internal func ingestServerEventForTesting(_ data: Data) {
        handleServerEvent(data)
    }

    private func handleServerEvent(_ data: Data) {
        if mode == .sonioxRealtime {
            guard let msg = try? JSONDecoder().decode(SonioxServerMessage.self, from: data) else { return }
            if let code = msg.error_code, code != 0 {
                let errType = msg.error_type ?? "\(code)"
                let errMsg = msg.error_message ?? "soniox error"
                markFailed("soniox:\(errType):\(errMsg)")
                return
            }
            if let errMsg = msg.error_message, !errMsg.isEmpty {
                markFailed("soniox:\(msg.error_type ?? "error"):\(errMsg)")
                return
            }
            let (full, sawFinalBoundary, isFinished): (String, Bool, Bool) = lock.withLock {
                var provisional = ""
                var boundary = false
                for tok in msg.tokens ?? [] {
                    let t = tok.text ?? ""
                    if t == "<end>" || t == "<fin>" {
                        boundary = true
                        sonioxTurns += 1
                        continue
                    }
                    if tok.is_final == true {
                        sonioxSettled += t
                        if t.contains("。") || t.contains("！") || t.contains("？") || t.contains(".") || t.contains("!") || t.contains("?") {
                            boundary = true
                        }
                    } else {
                        provisional += t
                    }
                }
                sonioxProvisional = provisional
                return (joinedLocked(), boundary, msg.finished == true)
            }
            if !full.isEmpty {
                onPartial(full, sawFinalBoundary || isFinished)
            }
            if isFinished {
                completeFinishIfWaiting(fallbackReason: nil)
            }
            return
        }

        if mode == .aliyunInference {
            guard let ev = try? JSONDecoder().decode(AliyunInferenceEvent.self, from: data),
                  let eventName = ev.header?.event?.lowercased() else { return }
            switch eventName {
            case "task-started":
                if let ws = lock.withLock({ task }) {
                    markReadyAndFlush(ws)
                }
            case "result-generated":
                guard let sent = ev.payload?.output?.sentence, sent.heartbeat != true else { return }
                let id = "s\(sent.sentence_id ?? 0)"
                let text = (sent.text ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                let isFinal = sent.sentence_end == true
                let full: String = lock.withLock {
                    if isFinal {
                        markCompletedLocked(id, transcript: text)
                    } else {
                        trackItemLocked(id)
                        deltas[id] = text
                    }
                    return joinedLocked()
                }
                if !full.isEmpty {
                    onPartial(full, isFinal)
                }
            case "task-finished":
                completeFinishIfWaiting(fallbackReason: nil)
            case "task-failed":
                let code = ev.header?.error_code ?? ""
                let msg = ev.header?.error_message ?? "task failed"
                let hasText = lock.withLock { finishing && !joinedLocked().isEmpty }
                if hasText {
                    completeFinishIfWaiting(fallbackReason: nil)
                } else {
                    markFailed("aliyun:\(code):\(msg)")
                }
            default:
                break
            }
            return
        }

        guard let ev = try? JSONDecoder().decode(ServerEvent.self, from: data),
              let evType = ev.type else { return }
        switch evType {
        case "session.created":
            if mode == .aliyunRealtime, let ws = lock.withLock({ task }) {
                sendAliyunSessionUpdateOnce(ws)
            }

        case "session.updated":
            if mode == .aliyunRealtime, let ws = lock.withLock({ task }) {
                markReadyAndFlush(ws)
            }

        case "session.finished":
            completeFinishIfWaiting(fallbackReason: nil)

        case "input_audio_buffer.committed":
            lock.withLock {
                uncommittedPCMBytes = 0
                softCommitInFlight = false
                if let id = ev.item_id, !id.isEmpty {
                    trackItemLocked(id)
                    if finishing {
                        commitPending = false
                        awaitingItemID = id
                    }
                }
            }

        case "conversation.item.input_audio_transcription.text":
            // Aliyun Qwen3-ASR-Realtime live preview: text (settled) + stash (draft).
            guard let id = ev.item_id, !id.isEmpty else { return }
            let combined = ((ev.text ?? "") + (ev.stash ?? "")).trimmingCharacters(in: .whitespacesAndNewlines)
            let full: String = lock.withLock {
                trackItemLocked(id)
                deltas[id] = combined
                return joinedLocked()
            }
            if !full.isEmpty {
                onPartial(full, false)
            }

        case "conversation.item.input_audio_transcription.delta":
            guard let id = ev.item_id, !id.isEmpty, let delta = ev.delta else { return }
            let full: String = lock.withLock {
                trackItemLocked(id)
                deltas[id, default: ""] += delta
                return joinedLocked()
            }
            if !full.isEmpty {
                onPartial(full, false)
            }

        case "conversation.item.input_audio_transcription.completed":
            guard let id = ev.item_id, !id.isEmpty else { return }
            let transcript = (ev.transcript ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            let (full, shouldFinish): (String, Bool) = lock.withLock {
                markCompletedLocked(id, transcript: transcript)
                let joined = joinedLocked()
                let done = (mode == .openaiRealtime)
                    && finishing && !commitPending && allItemsCompletedLocked()
                    && (awaitingItemID == nil || awaitingItemID == id)
                return (joined, done)
            }
            if !full.isEmpty {
                onPartial(full, true)
            }
            if shouldFinish {
                completeFinishIfWaiting(fallbackReason: nil)
            }

        case "error", "conversation.item.input_audio_transcription.failed":
            let code = ev.error?.code ?? ""
            if code == "input_audio_buffer_commit_empty" {
                let canFinish: Bool = lock.withLock {
                    commitPending = false
                    softCommitInFlight = false
                    return finishing && allItemsCompletedLocked()
                }
                if canFinish {
                    completeFinishIfWaiting(fallbackReason: nil)
                }
                return
            }
            let keepText = lock.withLock { mode == .aliyunRealtime && finishing && !joinedLocked().isEmpty }
            if keepText {
                completeFinishIfWaiting(fallbackReason: nil)
                return
            }
            markFailed("server:\(code):\(ev.error?.message ?? "error")")

        default:
            break
        }
    }

    private func markFailed(_ reason: String) {
        lock.withLock {
            if failedReason == nil {
                failedReason = reason
            }
        }
        completeFinishIfWaiting(fallbackReason: reason)
        wakeReadyWaiters()
    }

    private func completeFinishIfWaiting(fallbackReason: String?) {
        let resolved: (CheckedContinuation<FinishOutcome, Never>, FinishOutcome)? = lock.withLock {
            finishTimeoutTask?.cancel()
            finishTimeoutTask = nil
            guard let cont = finishContinuation else { return nil }
            finishContinuation = nil
            let text = joinedLocked()
            let turns = (mode == .sonioxRealtime) ? max(sonioxTurns, text.isEmpty ? 0 : 1) : completed.count
            let outcome = FinishOutcome(
                text: text.isEmpty ? nil : text,
                wsConnectMs: wsConnectMs,
                completedTurns: turns,
                fallbackReason: text.isEmpty ? (fallbackReason ?? failedReason ?? "empty") : nil
            )
            return (cont, outcome)
        }
        if let (cont, outcome) = resolved {
            closeInternal(reason: "done")
            cont.resume(returning: outcome)
        }
    }

    private func enqueueFrameLocked(
        _ message: URLSessionWebSocketTask.Message,
        completion: (@Sendable (Error?) -> Void)? = nil
    ) -> Bool {
        guard !closed, task != nil else { return false }
        outgoingQueue.append((message, completion))
        if isSendingFrame { return false }
        isSendingFrame = true
        return true
    }

    private func enqueueFrame(
        _ message: URLSessionWebSocketTask.Message,
        completion: (@Sendable (Error?) -> Void)? = nil
    ) {
        let shouldKick: Bool = lock.withLock {
            enqueueFrameLocked(message, completion: completion)
        }
        if shouldKick {
            drainNextFrame()
        }
    }

    private func drainNextFrame() {
        let next: (URLSessionWebSocketTask, URLSessionWebSocketTask.Message, (@Sendable (Error?) -> Void)?)? = lock.withLock {
            guard !closed, let ws = task, outgoingHead < outgoingQueue.count else {
                outgoingQueue.removeAll(keepingCapacity: false)
                outgoingHead = 0
                isSendingFrame = false
                return nil
            }
            let item = outgoingQueue[outgoingHead]
            outgoingHead += 1
            if outgoingHead == outgoingQueue.count {
                outgoingQueue.removeAll(keepingCapacity: false)
                outgoingHead = 0
            } else if outgoingHead >= 32 {
                outgoingQueue.removeFirst(outgoingHead)
                outgoingHead = 0
            }
            return (ws, item.0, item.1)
        }
        guard let (ws, msg, cb) = next else { return }
        ws.send(msg) { [weak self] err in
            cb?(err)
            self?.drainNextFrame()
        }
    }

    private func closeInternal(reason: String) {
        let (ws, recv, timer, createdTimer): (URLSessionWebSocketTask?, Task<Void, Never>?, Task<Void, Never>?, Task<Void, Never>?) = lock.withLock {
            if closed { return (nil, nil, nil, nil) }
            closed = true
            let w = task
            task = nil
            let r = receiveTask
            receiveTask = nil
            let t = finishTimeoutTask
            finishTimeoutTask = nil
            let ct = aliyunCreatedFallbackTask
            aliyunCreatedFallbackTask = nil
            pendingChunks.removeAll(keepingCapacity: false)
            outgoingQueue.removeAll(keepingCapacity: false)
            outgoingHead = 0
            isSendingFrame = false
            return (w, r, t, ct)
        }
        createdTimer?.cancel()
        timer?.cancel()
        recv?.cancel()
        ws?.cancel(with: .normalClosure, reason: Data(reason.utf8))
        wakeReadyWaiters()
    }

    private func trackItemLocked(_ id: String) {
        if itemIndexByID[id] == nil {
            itemIndexByID[id] = itemOrder.count
            itemOrder.append(id)
        }
    }

    private func markCompletedLocked(_ id: String, transcript: String) {
        trackItemLocked(id)
        completed[id] = transcript
        if let idx = itemIndexByID[id], idx < committedFrontier {
            committedPrefix = ""
            committedFrontier = 0
        }
        advanceCommittedFrontierLocked()
    }

    private func advanceCommittedFrontierLocked() {
        while committedFrontier < itemOrder.count {
            let id = itemOrder[committedFrontier]
            guard let done = completed[id] else { break }
            let trimmed = done.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty {
                Self.appendSegment(trimmed, to: &committedPrefix)
            }
            deltas.removeValue(forKey: id)
            committedFrontier += 1
        }
    }

    private func allItemsCompletedLocked() -> Bool {
        if committedFrontier == itemOrder.count { return true }
        for i in committedFrontier..<itemOrder.count where completed[itemOrder[i]] == nil {
            return false
        }
        return true
    }

    private func joinedLocked() -> String {
        if mode == .sonioxRealtime {
            return (sonioxSettled + sonioxProvisional).trimmingCharacters(in: .whitespacesAndNewlines)
        }
        if committedFrontier == itemOrder.count {
            return committedPrefix
        }
        var out = committedPrefix
        for i in committedFrontier..<itemOrder.count {
            let id = itemOrder[i]
            if let t = completed[id]?.trimmingCharacters(in: .whitespacesAndNewlines), !t.isEmpty {
                Self.appendSegment(t, to: &out)
            } else if let d = deltas[id]?.trimmingCharacters(in: .whitespacesAndNewlines), !d.isEmpty {
                Self.appendSegment(d, to: &out)
            }
        }
        return out
    }

    private static func appendSegment(_ segment: String, to out: inout String) {
        guard !segment.isEmpty else { return }
        if let prevLast = out.unicodeScalars.last, let curFirst = segment.unicodeScalars.first {
            if needsSpaceBetween(prevLast, curFirst) {
                out.append(" ")
            }
        }
        out.append(segment)
    }

    private static func needsSpaceBetween(_ a: UnicodeScalar, _ b: UnicodeScalar) -> Bool {
        if a == " " || b == " " || a == "\n" || b == "\n" { return false }
        func isCJK(_ s: UnicodeScalar) -> Bool {
            (0x4E00...0x9FFF).contains(s.value) || (0x3000...0x303F).contains(s.value) || (0xFF00...0xFFEF).contains(s.value)
        }
        return !isCJK(a) || !isCJK(b)
    }

    private static func elapsedMs(since start: ContinuousClock.Instant) -> Int {
        let d = start.duration(to: ContinuousClock.now)
        return Int(d.components.seconds * 1000 + d.components.attoseconds / 1_000_000_000_000_000)
    }
}
