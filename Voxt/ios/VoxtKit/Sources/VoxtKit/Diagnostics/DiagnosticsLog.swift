import Accelerate
import Foundation
import VoxtBridge

public enum DiagnosticsTimeRange: String, CaseIterable, Identifiable, Sendable {
    case last5Minutes
    case last30Minutes
    case last2Hours
    case today
    case all

    public var id: String { rawValue }

    public func cutoffDate(from now: Date = Date(), calendar: Calendar = .current) -> Date? {
        switch self {
        case .last5Minutes:
            return now.addingTimeInterval(-5 * 60)
        case .last30Minutes:
            return now.addingTimeInterval(-30 * 60)
        case .last2Hours:
            return now.addingTimeInterval(-2 * 60 * 60)
        case .today:
            return calendar.startOfDay(for: now)
        case .all:
            return nil
        }
    }
}

/// Secret-free provider summary attached to `config.json` in diagnostics exports.
public struct DiagnosticsProviderSummary: Codable, Equatable, Sendable {
    public var id: String
    public var providerID: String
    public var supportsSpeech: Bool
    public var supportsLanguage: Bool
    public var enabledModelCount: Int

    public init(id: String, providerID: String, supportsSpeech: Bool, supportsLanguage: Bool, enabledModelCount: Int) {
        self.id = id
        self.providerID = providerID
        self.supportsSpeech = supportsSpeech
        self.supportsLanguage = supportsLanguage
        self.enabledModelCount = enabledModelCount
    }
}

/// Secret-free connector summary attached to `config.json` in diagnostics exports.
public struct DiagnosticsConnectorSummary: Codable, Equatable, Sendable {
    public var id: String
    public var kind: String
    public var connected: Bool
    public var needsReconnect: Bool
    public var defaultTool: String
    public var discoveredToolCount: Int
    public var hasDestination: Bool

    public init(
        id: String,
        kind: String,
        connected: Bool,
        needsReconnect: Bool,
        defaultTool: String,
        discoveredToolCount: Int,
        hasDestination: Bool
    ) {
        self.id = id
        self.kind = kind
        self.connected = connected
        self.needsReconnect = needsReconnect
        self.defaultTool = defaultTool
        self.discoveredToolCount = discoveredToolCount
        self.hasDestination = hasDestination
    }
}

/// Non-secret snapshot of runtime settings attached to diagnostics exports.
/// Prompt fields are stripped/omitted unless `DiagnosticsConfig.includePrompts` is true.
public struct DiagnosticsConfigSnapshot: Codable, Equatable, Sendable {
    public var speechEngine: String
    public var speechPreset: String
    public var speechModel: String
    public var speechEndpoint: String
    public var llmPreset: String
    public var llmModel: String
    public var llmBaseURL: String
    public var mainLanguage: String
    public var otherLanguages: [String]
    public var transcribeCleanup: Bool
    public var transcribeStructure: Bool
    public var transcribeOmitTrailingPeriod: Bool?
    public var transcribeChineseSpacing: String?
    public var translateCleanup: Bool
    public var translateTargetLanguage: String
    public var dictionaryTermCount: Int
    public var liveStreamingEnabled: Bool
    public var speculativeHeadStartEnabled: Bool
    public var predictedOutputsEnabled: Bool
    public var experimentalInKeyboardMic: Bool
    public var transcribeSystemPrompt: String?
    public var translateSystemPrompt: String?
    public var customTranscribeRules: String?
    public var customTranslateRules: String?
    public var providers: [DiagnosticsProviderSummary]?
    public var connectors: [DiagnosticsConnectorSummary]?

    public init(
        speechEngine: String = "",
        speechPreset: String = "",
        speechModel: String = "",
        speechEndpoint: String = "",
        llmPreset: String = "",
        llmModel: String = "",
        llmBaseURL: String = "",
        mainLanguage: String = "",
        otherLanguages: [String] = [],
        transcribeCleanup: Bool = true,
        transcribeStructure: Bool = false,
        transcribeOmitTrailingPeriod: Bool? = nil,
        transcribeChineseSpacing: String? = nil,
        translateCleanup: Bool = true,
        translateTargetLanguage: String = "en",
        dictionaryTermCount: Int = 0,
        liveStreamingEnabled: Bool = true,
        speculativeHeadStartEnabled: Bool = true,
        predictedOutputsEnabled: Bool = true,
        experimentalInKeyboardMic: Bool = false,
        transcribeSystemPrompt: String? = nil,
        translateSystemPrompt: String? = nil,
        customTranscribeRules: String? = nil,
        customTranslateRules: String? = nil,
        providers: [DiagnosticsProviderSummary]? = nil,
        connectors: [DiagnosticsConnectorSummary]? = nil
    ) {
        self.speechEngine = speechEngine
        self.speechPreset = speechPreset
        self.speechModel = speechModel
        self.speechEndpoint = speechEndpoint
        self.llmPreset = llmPreset
        self.llmModel = llmModel
        self.llmBaseURL = llmBaseURL
        self.mainLanguage = mainLanguage
        self.otherLanguages = otherLanguages
        self.transcribeCleanup = transcribeCleanup
        self.transcribeStructure = transcribeStructure
        self.transcribeOmitTrailingPeriod = transcribeOmitTrailingPeriod
        self.transcribeChineseSpacing = transcribeChineseSpacing
        self.translateCleanup = translateCleanup
        self.translateTargetLanguage = translateTargetLanguage
        self.dictionaryTermCount = dictionaryTermCount
        self.liveStreamingEnabled = liveStreamingEnabled
        self.speculativeHeadStartEnabled = speculativeHeadStartEnabled
        self.predictedOutputsEnabled = predictedOutputsEnabled
        self.experimentalInKeyboardMic = experimentalInKeyboardMic
        self.transcribeSystemPrompt = transcribeSystemPrompt
        self.translateSystemPrompt = translateSystemPrompt
        self.customTranscribeRules = customTranscribeRules
        self.customTranslateRules = customTranslateRules
        self.providers = providers
        self.connectors = connectors
    }

    public init(
        settings: AppSettings,
        transcribeSystemPrompt: String? = nil,
        translateSystemPrompt: String? = nil,
        providers: [DiagnosticsProviderSummary]? = nil,
        connectors: [DiagnosticsConnectorSummary]? = nil
    ) {
        self.init(
            speechEngine: settings.speech.engine.rawValue,
            speechPreset: settings.speech.preset,
            speechModel: settings.speech.model,
            speechEndpoint: settings.speech.endpoint,
            llmPreset: settings.languageModel.preset,
            llmModel: settings.languageModel.model,
            llmBaseURL: settings.languageModel.baseURL,
            mainLanguage: settings.mainLanguage(),
            otherLanguages: settings.general.otherLanguages,
            transcribeCleanup: settings.transcribe.cleanup,
            transcribeStructure: settings.transcribe.structure,
            transcribeOmitTrailingPeriod: settings.transcribe.omitTrailingPeriod,
            transcribeChineseSpacing: settings.transcribe.chineseSpacing.rawValue,
            translateCleanup: settings.translate.cleanup,
            translateTargetLanguage: settings.translate.targetLanguage,
            dictionaryTermCount: settings.activeTerms.count,
            liveStreamingEnabled: settings.developer.liveStreamingEnabled,
            speculativeHeadStartEnabled: settings.developer.speculativeHeadStartEnabled,
            predictedOutputsEnabled: settings.developer.predictedOutputsEnabled,
            experimentalInKeyboardMic: settings.developer.experimentalInKeyboardMic,
            transcribeSystemPrompt: transcribeSystemPrompt ?? (settings.developer.transcribeSystemPromptOverride.isEmpty ? nil : settings.developer.transcribeSystemPromptOverride),
            translateSystemPrompt: translateSystemPrompt ?? (settings.developer.translateSystemPromptOverride.isEmpty ? nil : settings.developer.translateSystemPromptOverride),
            customTranscribeRules: settings.transcribe.prompt.isEmpty ? nil : settings.transcribe.prompt,
            customTranslateRules: settings.translate.prompt.isEmpty ? nil : settings.translate.prompt,
            providers: providers,
            connectors: connectors
        )
    }

    /// Returns a copy safe for diagnostics export: redacts URL credentials/secret
    /// query parameters and strips prompt fields unless `includePrompts` is true.
    public func sanitized(includePrompts: Bool) -> DiagnosticsConfigSnapshot {
        var copy = self
        copy.speechEndpoint = DiagnosticsLog.sanitizeURLForDiagnostics(copy.speechEndpoint)
        copy.llmBaseURL = DiagnosticsLog.sanitizeURLForDiagnostics(copy.llmBaseURL)
        if !includePrompts {
            copy.transcribeSystemPrompt = nil
            copy.translateSystemPrompt = nil
            copy.customTranscribeRules = nil
            copy.customTranslateRules = nil
        }
        return copy
    }
}

public enum DiagnosticsCategory: String, Codable, Sendable {
    case app
    case audio
    case asr
    case headstart
    case llm
    case keyboard
    case session
    case connector
    case provider
    case ui
    case crash
}

public struct DiagnosticsConfig: Codable, Equatable, Sendable {
    public var enabled: Bool
    public var includeTextContent: Bool
    public var includePrompts: Bool
    public var includeAudioDiagnostics: Bool

    public var hasSensitiveCapture: Bool {
        includeTextContent || includePrompts || includeAudioDiagnostics
    }

    public init(
        enabled: Bool = true,
        includeTextContent: Bool = false,
        includePrompts: Bool = false,
        includeAudioDiagnostics: Bool = false
    ) {
        self.enabled = enabled
        self.includeTextContent = includeTextContent
        self.includePrompts = includePrompts
        self.includeAudioDiagnostics = includeAudioDiagnostics
    }
}

public struct DiagnosticsEvent: Codable, Equatable, Sendable, Identifiable {
    public let id: UUID
    public let timestamp: Date
    public let category: DiagnosticsCategory
    public let name: String
    public let durationMs: Int?
    public let fields: [String: String]

    public init(
        id: UUID = UUID(),
        timestamp: Date = Date(),
        category: DiagnosticsCategory,
        name: String,
        durationMs: Int? = nil,
        fields: [String: String] = [:]
    ) {
        self.id = id
        self.timestamp = timestamp
        self.category = category
        self.name = name
        self.durationMs = durationMs
        self.fields = fields
    }
}

/// Thread-safe, privacy-tiered ring-buffer diagnostics and telemetry logger.
/// Lightweight standard mode (timings, error codes, memory, battery) is on by
/// default (< 3 MB, 7-day rolling window). Text, prompts, and audio stay off
/// unless explicitly opted in, and API keys / auth tokens are always stripped.
/// Turning `enabled` off immediately stops recording and clears both events and telemetry.
public final class DiagnosticsLog: @unchecked Sendable {
    public static let shared = DiagnosticsLog()

    private static let textKeys: Set<String> = ["speech", "result", "partial", "source", "text"]
    private static let promptKeys: Set<String> = ["prompt", "rules", "system"]
    private static let secretFragments: [String] = ["key", "token", "secret", "auth", "password"]
    private static let maxFieldValueLength: Int = 512

    private let maxEvents: Int
    private let lock = NSLock()
    private var config = DiagnosticsConfig()
    private var hasConfigured = false
    private var buffer: [DiagnosticsEvent] = []
    private var telemetryBuffer: [DiagnosticsStore.TelemetryRun] = []
    private var store: DiagnosticsStore?
    private let audioComparisonDir: URL

    public init(maxEvents: Int = 2000, audioComparisonDir: URL? = nil, databaseURL: URL? = nil) {
        self.maxEvents = max(1, maxEvents)
        self.audioComparisonDir = audioComparisonDir ?? FileManager.default.temporaryDirectory.appendingPathComponent("voxt-diag-audio", isDirectory: true)
        if let databaseURL {
            self.store = try? DiagnosticsStore(url: databaseURL)
        }
    }

    /// Attaches a persistent SQLite3 WAL store (e.g. shared App Group `diagnostics.sqlite`)
    /// so recorded events survive iOS crashes/evictions and stay queryable across restarts.
    public func attachDatabase(url: URL) {
        guard let opened = try? DiagnosticsStore(url: url) else { return }
        lock.withLock {
            self.store = opened
        }
    }

    public func currentConfig() -> DiagnosticsConfig {
        lock.withLock { config }
    }

    public func setConfig(_ newConfig: DiagnosticsConfig) {
        let (shouldPurgeAudio, activeStore, shouldPurgeTakeLog): (Bool, DiagnosticsStore?, Bool) = lock.withLock {
            let wasEnabled = config.enabled
            let hadAudio = config.includeAudioDiagnostics
            let wasConfigured = hasConfigured
            hasConfigured = true
            config = newConfig
            let turnedOff = wasConfigured && wasEnabled && !newConfig.enabled
            if turnedOff {
                buffer.removeAll(keepingCapacity: false)
                telemetryBuffer.removeAll(keepingCapacity: false)
            }
            let shouldPurgeAudio = turnedOff || (hadAudio && !newConfig.includeAudioDiagnostics)
            return (shouldPurgeAudio, turnedOff ? store : nil, turnedOff)
        }
        activeStore?.clear(source: "app")
        activeStore?.clearTelemetryRuns()
        if shouldPurgeAudio {
            removeAudioComparisonFiles()
        }
        if shouldPurgeTakeLog && self === DiagnosticsLog.shared {
            TakeLog.shared?.clearFiles()
        }
    }

    public func recordTelemetryRun(_ run: DiagnosticsStore.TelemetryRun) {
        let activeStore: DiagnosticsStore? = lock.withLock {
            guard config.enabled else { return nil }
            if let store { return store }
            telemetryBuffer.append(run)
            if telemetryBuffer.count > 2000 {
                telemetryBuffer.removeFirst(telemetryBuffer.count - 2000)
            }
            return nil
        }
        activeStore?.recordTelemetryRun(run)
    }

    public func queryTelemetryRuns(since cutoff: Date? = nil, limit: Int = 5000) -> [DiagnosticsStore.TelemetryRun] {
        let (activeStore, fallback): (DiagnosticsStore?, [DiagnosticsStore.TelemetryRun]) = lock.withLock {
            (store, telemetryBuffer)
        }
        if let activeStore {
            return activeStore.queryTelemetryRuns(since: cutoff, limit: limit)
        }
        let filtered = cutoff.map { cut in fallback.filter { $0.timestamp >= cut } } ?? fallback
        return Array(filtered.suffix(max(1, limit)))
    }

    public func clearTelemetryRuns() {
        let activeStore: DiagnosticsStore? = lock.withLock {
            telemetryBuffer.removeAll(keepingCapacity: false)
            return store
        }
        activeStore?.clearTelemetryRuns()
    }

    public func record(
        _ category: DiagnosticsCategory,
        _ name: String,
        durationMs: Int? = nil,
        fields: [String: String] = [:],
        timestamp: Date = Date()
    ) {
        let cfg: DiagnosticsConfig = lock.withLock { config }
        guard cfg.enabled else { return }

        var sanitized: [String: String] = [:]
        sanitized.reserveCapacity(fields.count)
        for (rawKey, rawValue) in fields {
            let key = rawKey.lowercased()
            if Self.isSecretField(key: key, value: rawValue) {
                sanitized[rawKey] = "[REDACTED]"
            } else if Self.textKeys.contains(key) {
                sanitized[rawKey] = cfg.includeTextContent ? rawValue : "<redacted len=\(rawValue.count)>"
            } else if Self.promptKeys.contains(key) {
                sanitized[rawKey] = cfg.includePrompts ? rawValue : "<redacted len=\(rawValue.count)>"
            } else {
                sanitized[rawKey] = Self.cappedFieldValue(rawValue)
            }
        }

        let event = DiagnosticsEvent(
            timestamp: timestamp,
            category: category,
            name: name,
            durationMs: durationMs,
            fields: sanitized
        )
        let activeStore: DiagnosticsStore? = lock.withLock {
            guard config.enabled else { return nil }
            if let store { return store }
            if buffer.count >= maxEvents {
                buffer.removeFirst(buffer.count - maxEvents + 1)
            }
            buffer.append(event)
            return nil
        }
        if let activeStore {
            activeStore.append(
                DiagnosticsStore.Row(
                    id: event.id,
                    timestamp: event.timestamp,
                    source: "app",
                    category: event.category.rawValue,
                    name: event.name,
                    durationMs: event.durationMs,
                    fields: event.fields
                ),
                maxRowsPerSource: maxEvents
            )
        }
    }

    public func events() -> [DiagnosticsEvent] {
        let activeStore = lock.withLock { store }
        if let activeStore {
            return activeStore.query(source: "app", limit: maxEvents).compactMap(Self.eventFromRow)
        }
        return lock.withLock { buffer }
    }

    public func filteredEvents(
        in timeRange: DiagnosticsTimeRange,
        now: Date = Date(),
        calendar: Calendar = .current
    ) -> [DiagnosticsEvent] {
        let cutoff = timeRange.cutoffDate(from: now, calendar: calendar)
        let activeStore = lock.withLock { store }
        if let activeStore {
            return activeStore.query(source: "app", since: cutoff, limit: maxEvents).compactMap(Self.eventFromRow)
        }
        let allEvents = events()
        guard let cutoff else {
            return allEvents
        }
        return allEvents.filter { $0.timestamp >= cutoff }
    }

    private static func eventFromRow(_ row: DiagnosticsStore.Row) -> DiagnosticsEvent? {
        guard let cat = DiagnosticsCategory(rawValue: row.category) else { return nil }
        return DiagnosticsEvent(
            id: row.id,
            timestamp: row.timestamp,
            category: cat,
            name: row.name,
            durationMs: row.durationMs,
            fields: row.fields
        )
    }

    public static func filterKeyboardEvents(
        _ entries: [DictationChannel.KeyboardDiagnosticEntry],
        in timeRange: DiagnosticsTimeRange,
        now: Date = Date(),
        calendar: Calendar = .current
    ) -> [DictationChannel.KeyboardDiagnosticEntry] {
        guard let cutoff = timeRange.cutoffDate(from: now, calendar: calendar) else {
            return entries
        }
        return entries.filter { $0.timestamp >= cutoff }
    }

    public var count: Int {
        let activeStore = lock.withLock { store }
        if let activeStore {
            return activeStore.count(source: "app")
        }
        return lock.withLock { buffer.count }
    }

    public func clear() {
        let activeStore: DiagnosticsStore? = lock.withLock {
            buffer.removeAll(keepingCapacity: false)
            telemetryBuffer.removeAll(keepingCapacity: false)
            return store
        }
        activeStore?.clear(source: "app")
        activeStore?.clearTelemetryRuns()
        removeAudioComparisonFiles()
        if self === DiagnosticsLog.shared {
            TakeLog.shared?.clearFiles()
        }
    }

    /// Opt-in A/B audio snapshot paths (only populated when both `enabled` and
    /// `includeAudioDiagnostics` are true).
    public struct AudioComparison: Equatable, Sendable {
        public let rawURL: URL
        public let cleanedURL: URL?
        public let capturedAt: Date
    }

    /// Saves the most recent raw recording WAV for opt-in audio diagnostics.
    /// No-op unless both debug logging and `includeAudioDiagnostics` are enabled.
    public func saveRawAudioSnapshot(samples: [Float], sampleRate: Int = Recording.sampleRate) {
        let cfg = currentConfig()
        guard cfg.enabled, cfg.includeAudioDiagnostics, !samples.isEmpty else { return }
        let wav = WAV.encode(samples, sampleRate: sampleRate)
        let dir = audioComparisonDir
        let rawURL = dir.appendingPathComponent("voxt-last-raw.wav")
        let cleanedURL = dir.appendingPathComponent("voxt-last-cleaned.wav")
        lock.withLock {
            try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            try? FileManager.default.removeItem(at: cleanedURL)
            try? wav.write(to: rawURL, options: .atomic)
        }
    }

    /// Saves the most recent 16-bit little-endian mono PCM recording (e.g. from the
    /// in-keyboard capture path) into the opt-in audio diagnostics slot and clears any
    /// stale denoised snapshot from an earlier take.
    public func saveRawAudioSnapshot(pcm16: Data, sampleRate: Int = Recording.sampleRate) {
        let count = pcm16.count / 2
        guard count > 0 else { return }
        var samples = [Float](repeating: 0, count: count)
        pcm16.withUnsafeBytes { raw in
            let ptr = raw.bindMemory(to: Int16.self)
            for i in 0..<count {
                samples[i] = Float(Int16(littleEndian: ptr[i])) / 32768.0
            }
        }
        saveRawAudioSnapshot(samples: samples, sampleRate: sampleRate)
    }

    /// Saves the denoised/leveled WAV paired with the latest raw audio snapshot.
    public func saveCleanedAudioSnapshot(samples: [Float], sampleRate: Int = Recording.sampleRate) {
        let cfg = currentConfig()
        guard cfg.enabled, cfg.includeAudioDiagnostics, !samples.isEmpty else { return }
        let wav = WAV.encode(samples, sampleRate: sampleRate)
        let dir = audioComparisonDir
        let cleanedURL = dir.appendingPathComponent("voxt-last-cleaned.wav")
        lock.withLock {
            try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            try? wav.write(to: cleanedURL, options: .atomic)
        }
    }

    /// Returns the last saved raw (and optional denoised) WAV URLs when opt-in
    /// audio diagnostics are enabled.
    public func latestAudioComparison() -> AudioComparison? {
        let cfg = currentConfig()
        guard cfg.enabled, cfg.includeAudioDiagnostics else { return nil }
        return lock.withLock {
            let rawURL = audioComparisonDir.appendingPathComponent("voxt-last-raw.wav")
            guard FileManager.default.fileExists(atPath: rawURL.path) else { return nil }
            let cleanedURL = audioComparisonDir.appendingPathComponent("voxt-last-cleaned.wav")
            let hasCleaned = FileManager.default.fileExists(atPath: cleanedURL.path)
            let mtime = (try? FileManager.default.attributesOfItem(atPath: rawURL.path)[.modificationDate] as? Date) ?? Date()
            return AudioComparison(rawURL: rawURL, cleanedURL: hasCleaned ? cleanedURL : nil, capturedAt: mtime)
        }
    }

    private func removeAudioComparisonFiles() {
        lock.withLock {
            if let dbURL = store?.url,
               dbURL.deletingLastPathComponent().standardizedFileURL == audioComparisonDir.standardizedFileURL {
                let items = (try? FileManager.default.contentsOfDirectory(at: audioComparisonDir, includingPropertiesForKeys: nil)) ?? []
                for item in items where ["wav", "m4a", "caf"].contains(item.pathExtension.lowercased()) {
                    try? FileManager.default.removeItem(at: item)
                }
            } else {
                try? FileManager.default.removeItem(at: audioComparisonDir)
            }
        }
    }

    /// Computes non-sensitive raw capture acoustic metrics over 16 kHz mono samples
    /// so every dictation records floor, speech level, SNR, silence ratios, and
    /// clipping/low-volume warnings without storing any voice content.
    /// Runs in a single L1-cache-hot vectorized `vDSP` + SIMD pass over `samples`.
    public static func analyzeRawAudio(_ samples: [Float], sampleRate: Int = Recording.sampleRate) -> [String: String] {
        guard !samples.isEmpty, sampleRate > 0 else { return ["samples": "0"] }
        let minDB = -120.0
        let sampleCount = samples.count
        let frameSamples = max(sampleRate * 20 / 1000, 1)
        let zeroFrameSamples = max(sampleRate / 100, 1) // 10 ms frames
        let zeroThreshold: Float = 1e-4 // ~ -80 dBFS hard digital-zero gate floor
        let clipThreshold: Float = 0.99

        let frameCount = max(sampleCount / frameSamples, 1)
        var frameDBs: [Double] = []
        frameDBs.reserveCapacity(frameCount)

        var totalSq = 0.0
        var maxAbs = 0.0
        var clipped = 0
        var exactZeroCount = 0
        var maxZeroRunFrames = 0
        var currentZeroRunFrames = 0
        let twoSubframesPerFrame = (frameSamples == 2 * zeroFrameSamples)

        @inline(__always)
        func updateZeroRun(subframePeak: Float) {
            if subframePeak < zeroThreshold {
                currentZeroRunFrames += 1
                if currentZeroRunFrames > maxZeroRunFrames {
                    maxZeroRunFrames = currentZeroRunFrames
                }
            } else {
                currentZeroRunFrames = 0
            }
        }

        @inline(__always)
        func countThresholds(ptr: UnsafePointer<Float>, length: Int, framePeak: Float) {
            if framePeak < zeroThreshold {
                exactZeroCount += length
                return
            }
            let checkClip = framePeak >= clipThreshold
            let raw = UnsafeRawPointer(ptr)
            let vecLimit = length & ~7
            let zeroVec = SIMD8<Float>(repeating: zeroThreshold)
            let negZeroVec = SIMD8<Float>(repeating: -zeroThreshold)
            let clipVec = SIMD8<Float>(repeating: clipThreshold)
            let negClipVec = SIMD8<Float>(repeating: -clipThreshold)
            var idx = 0
            while idx < vecLimit {
                let v = raw.loadUnaligned(fromByteOffset: idx &* 4, as: SIMD8<Float>.self)
                let belowZero = (v .> negZeroVec) .& (v .< zeroVec)
                if any(belowZero) {
                    for lane in 0..<8 where belowZero[lane] {
                        exactZeroCount += 1
                    }
                }
                if checkClip {
                    let isClipped = (v .>= clipVec) .| (v .<= negClipVec)
                    if any(isClipped) {
                        for lane in 0..<8 where isClipped[lane] {
                            clipped += 1
                        }
                    }
                }
                idx &+= 8
            }
            while idx < length {
                let a = abs(ptr[idx])
                if a < zeroThreshold { exactZeroCount += 1 }
                if checkClip && a >= clipThreshold { clipped += 1 }
                idx &+= 1
            }
        }

        samples.withUnsafeBufferPointer { buf in
            guard let base = buf.baseAddress else { return }
            var coveredSamples = 0
            for f in 0..<frameCount {
                let start = f * frameSamples
                let end = min(start + frameSamples, sampleCount)
                let len = end - start
                let framePtr = base.advanced(by: start)
                var frameSq: Float = 0
                var framePeak: Float = 0
                vDSP_svesq(framePtr, 1, &frameSq, vDSP_Length(len))
                vDSP_maxmgv(framePtr, 1, &framePeak, vDSP_Length(len))

                totalSq += Double(frameSq)
                if Double(framePeak) > maxAbs { maxAbs = Double(framePeak) }
                let r = sqrt(Double(frameSq) / Double(max(len, 1)))
                frameDBs.append(r > 0 ? max(20.0 * log10(r), minDB) : minDB)

                countThresholds(ptr: framePtr, length: len, framePeak: framePeak)

                if twoSubframesPerFrame {
                    if framePeak < zeroThreshold {
                        let subCount = len / zeroFrameSamples
                        for _ in 0..<subCount {
                            updateZeroRun(subframePeak: 0)
                        }
                    } else {
                        if len >= zeroFrameSamples {
                            var subPeak0: Float = 0
                            vDSP_maxmgv(framePtr, 1, &subPeak0, vDSP_Length(zeroFrameSamples))
                            updateZeroRun(subframePeak: subPeak0)
                        }
                        if len >= 2 * zeroFrameSamples {
                            var subPeak1: Float = 0
                            vDSP_maxmgv(framePtr.advanced(by: zeroFrameSamples), 1, &subPeak1, vDSP_Length(zeroFrameSamples))
                            updateZeroRun(subframePeak: subPeak1)
                        }
                    }
                }
                coveredSamples = end
            }

            if coveredSamples < sampleCount {
                let remLen = sampleCount - coveredSamples
                let remPtr = base.advanced(by: coveredSamples)
                var remSq: Float = 0
                var remPeak: Float = 0
                vDSP_svesq(remPtr, 1, &remSq, vDSP_Length(remLen))
                vDSP_maxmgv(remPtr, 1, &remPeak, vDSP_Length(remLen))
                totalSq += Double(remSq)
                if Double(remPeak) > maxAbs { maxAbs = Double(remPeak) }
                countThresholds(ptr: remPtr, length: remLen, framePeak: remPeak)

                if twoSubframesPerFrame && remLen >= zeroFrameSamples {
                    var subPeak: Float = 0
                    vDSP_maxmgv(remPtr, 1, &subPeak, vDSP_Length(zeroFrameSamples))
                    updateZeroRun(subframePeak: subPeak)
                }
            }

            if !twoSubframesPerFrame {
                let zeroFrameCount = sampleCount / zeroFrameSamples
                for zf in 0..<zeroFrameCount {
                    var subPeak: Float = 0
                    vDSP_maxmgv(base.advanced(by: zf * zeroFrameSamples), 1, &subPeak, vDSP_Length(zeroFrameSamples))
                    updateZeroRun(subframePeak: subPeak)
                }
            }
        }

        let exactZeroPct = Double(exactZeroCount) / Double(sampleCount) * 100.0
        let maxZeroRunMs = maxZeroRunFrames * 10
        let rms = sqrt(totalSq / Double(sampleCount))
        let rmsDB = rms > 0 ? max(20.0 * log10(rms), minDB) : minDB
        let peakDB = maxAbs > 0 ? max(20.0 * log10(maxAbs), minDB) : minDB
        let sorted = frameDBs.sorted()
        func pct(_ p: Double) -> Double {
            let idx = min(max(Int((Double(sorted.count - 1) * p).rounded()), 0), sorted.count - 1)
            return sorted[idx]
        }
        let p10 = pct(0.10)
        let p90 = pct(0.90)
        let snr = max(0.0, p90 - p10)
        let speechThresh = max(p10 + 6.0, -58.0)
        let silentFrames = frameDBs.filter { $0 < speechThresh }.count
        let silencePct = Int((Double(silentFrames) / Double(frameDBs.count) * 100.0).rounded())

        let firstSpeech = frameDBs.firstIndex(where: { $0 >= speechThresh }) ?? frameDBs.count
        let lastSpeech = frameDBs.lastIndex(where: { $0 >= speechThresh }) ?? -1
        let leadSilMs = firstSpeech * 20
        let trailSilMs = lastSpeech >= 0 ? (frameDBs.count - 1 - lastSpeech) * 20 : frameDBs.count * 20

        var warnings: [String] = []
        if p90 < -42.0 { warnings.append("lowVolume") }
        if p10 > -36.0 { warnings.append("highNoiseFloor") }
        if snr < 10.0 && p90 > -55.0 { warnings.append("lowSNR") }
        if clipped > 0 { warnings.append("clipping") }
        if (maxZeroRunMs >= 180 && exactZeroPct >= 10.0) || maxZeroRunMs >= 300 {
            warnings.append("zeroGated")
        }

        var fields: [String: String] = [
            "durMs": "\(samples.count * 1000 / sampleRate)",
            "rmsDB": String(format: "%.1f", rmsDB),
            "peakDB": String(format: "%.1f", peakDB),
            "p10FloorDB": String(format: "%.1f", p10),
            "p90SpeechDB": String(format: "%.1f", p90),
            "estSNRDB": String(format: "%.1f", snr),
            "silencePct": "\(silencePct)%",
            "leadSilMs": "\(leadSilMs)",
            "trailSilMs": "\(trailSilMs)",
            "clipped": "\(clipped)",
            "exactZeroPct": String(format: "%.1f%%", exactZeroPct),
            "maxZeroRunMs": "\(maxZeroRunMs)",
        ]
        if !warnings.isEmpty {
            fields["warn"] = warnings.joined(separator: ",")
        }
        return fields
    }

    public struct AudioSnapshotReference: Equatable, Sendable {
        public let archivePath: String
        public let fileURL: URL
        public let byteCount: Int
        public let capturedAt: Date

        public init(archivePath: String, fileURL: URL, byteCount: Int, capturedAt: Date) {
            self.archivePath = archivePath
            self.fileURL = fileURL
            self.byteCount = byteCount
            self.capturedAt = capturedAt
        }
    }

    /// Returns all currently available opt-in WAV snapshots mapped to their bundle paths
    /// (`audio/raw.wav`, `audio/cleaned.wav`, or `audio/<filename>.wav`).
    public func audioSnapshotReferences() -> [AudioSnapshotReference] {
        let cfg = currentConfig()
        guard cfg.enabled, cfg.includeAudioDiagnostics else { return [] }
        return lock.withLock {
            Self.collectAudioSnapshotReferencesLocked(in: audioComparisonDir)
        }
    }

    private static func collectAudioSnapshotReferencesLocked(in dir: URL) -> [AudioSnapshotReference] {
        let fm = FileManager.default
        guard let urls = try? fm.contentsOfDirectory(
            at: dir,
            includingPropertiesForKeys: [.fileSizeKey, .contentModificationDateKey, .isRegularFileKey],
            options: [.skipsHiddenFiles]
        ) else {
            return []
        }

        var refs: [AudioSnapshotReference] = []
        for fileURL in urls {
            guard fileURL.pathExtension.lowercased() == "wav" else { continue }
            let values = try? fileURL.resourceValues(forKeys: [.fileSizeKey, .contentModificationDateKey, .isRegularFileKey])
            if values?.isRegularFile == false { continue }
            let filename = fileURL.lastPathComponent
            let archivePath: String
            switch filename {
            case "voxt-last-raw.wav":
                archivePath = "audio/raw.wav"
            case "voxt-last-cleaned.wav":
                archivePath = "audio/cleaned.wav"
            default:
                archivePath = "audio/\(filename)"
            }
            let size = values?.fileSize ?? (try? Data(contentsOf: fileURL).count) ?? 0
            let capturedAt = values?.contentModificationDate ?? Date()
            refs.append(AudioSnapshotReference(
                archivePath: archivePath,
                fileURL: fileURL,
                byteCount: size,
                capturedAt: capturedAt
            ))
        }

        func sortOrder(_ path: String) -> (Int, String) {
            switch path {
            case "audio/raw.wav": return (0, path)
            case "audio/cleaned.wav": return (1, path)
            default: return (2, path)
            }
        }
        return refs.sorted { sortOrder($0.archivePath) < sortOrder($1.archivePath) }
    }

    public func exportReport(
        appVersion: String,
        osVersion: String,
        speechEngine: String,
        llmPreset: String,
        keyboardEvents: [DictationChannel.KeyboardDiagnosticEntry] = [],
        timeRange: DiagnosticsTimeRange = .all,
        snapshot: DiagnosticsConfigSnapshot? = nil,
        systemSnapshot: DiagnosticsSystemSnapshot? = nil,
        crashArtifacts: [DiagnosticsCrashArtifact] = [],
        anonymize: Bool = false,
        compactPrompts: Bool = false,
        now: Date = Date()
    ) -> String {
        let (cfg, bufferedEvents, activeStore, audioRefs): (DiagnosticsConfig, [DiagnosticsEvent], DiagnosticsStore?, [AudioSnapshotReference]) = lock.withLock {
            let refs = (config.enabled && config.includeAudioDiagnostics)
                ? Self.collectAudioSnapshotReferencesLocked(in: audioComparisonDir)
                : []
            return (config, buffer, store, refs)
        }
        let allEvents = activeStore.map { $0.query(source: "app", limit: maxEvents).compactMap(Self.eventFromRow) } ?? bufferedEvents
        return Self.renderReport(
            cfg: cfg,
            allEvents: allEvents,
            audioRefs: audioRefs,
            appVersion: appVersion,
            osVersion: osVersion,
            speechEngine: speechEngine,
            llmPreset: llmPreset,
            keyboardEvents: keyboardEvents,
            timeRange: timeRange,
            snapshot: snapshot,
            systemSnapshot: systemSnapshot,
            crashArtifacts: crashArtifacts,
            anonymize: anonymize,
            compactPrompts: compactPrompts,
            now: now
        )
    }

    /// Exports a single-file diagnostics bundle into `directory`:
    /// - When audio snapshots exist OR `preferZip` is `true`, creates
    ///   `voxt-diagnostics-<timestamp>.zip` containing `report.txt`, `config.json`,
    ///   `system.json`, `events.json`, `eval_samples.json`, `crashes/*`, and any opt-in `audio/*.wav`.
    /// - When text-only and `preferZip == false`, writes `voxt-diagnostics-<timestamp>.txt`.
    public func exportBundle(
        appVersion: String,
        build: String = "",
        osVersion: String = ProcessInfo.processInfo.operatingSystemVersionString,
        speechSummary: String,
        llmSummary: String,
        keyboardEvents: [DictationChannel.KeyboardDiagnosticEntry] = [],
        timeRange: DiagnosticsTimeRange = .all,
        snapshot: DiagnosticsConfigSnapshot? = nil,
        systemSnapshot: DiagnosticsSystemSnapshot? = nil,
        crashArtifacts: [DiagnosticsCrashArtifact] = [],
        extraAudioFiles: [AudioSnapshotReference] = [],
        recentHistoryEntries: [HistoryEntry] = [],
        takeLogURL: URL? = nil,
        preferZip: Bool = true,
        anonymize: Bool = false,
        now: Date = Date(),
        to directory: URL
    ) throws -> URL {
        let (cfg, bufferedEvents, activeStore, snapshotRefs): (DiagnosticsConfig, [DiagnosticsEvent], DiagnosticsStore?, [AudioSnapshotReference]) = lock.withLock {
            let refs = (config.enabled && config.includeAudioDiagnostics)
                ? Self.collectAudioSnapshotReferencesLocked(in: audioComparisonDir)
                : []
            return (config, buffer, store, refs)
        }
        let allEvents = activeStore.map { $0.query(source: "app", limit: maxEvents).compactMap(Self.eventFromRow) } ?? bufferedEvents

        // Merge any archived recordings passed by the host when audio diagnostics are opted in,
        // without overwriting existing snapshot paths or forcing any audio re-encoding.
        var audioRefs = snapshotRefs
        if cfg.enabled && cfg.includeAudioDiagnostics && !extraAudioFiles.isEmpty {
            var seenPaths = Set(audioRefs.map(\.archivePath))
            for extra in extraAudioFiles {
                guard FileManager.default.fileExists(atPath: extra.fileURL.path) else { continue }
                if !seenPaths.contains(extra.archivePath) {
                    audioRefs.append(extra)
                    seenPaths.insert(extra.archivePath)
                }
            }
        }

        let formattedVersion: String
        if build.isEmpty || appVersion.contains("(\(build))") {
            formattedVersion = appVersion
        } else {
            formattedVersion = "\(appVersion) (\(build))"
        }

        let report = Self.renderReport(
            cfg: cfg,
            allEvents: allEvents,
            audioRefs: audioRefs,
            appVersion: formattedVersion,
            osVersion: osVersion,
            speechEngine: speechSummary,
            llmPreset: llmSummary,
            keyboardEvents: keyboardEvents,
            timeRange: timeRange,
            snapshot: snapshot,
            systemSnapshot: systemSnapshot,
            crashArtifacts: crashArtifacts,
            anonymize: anonymize,
            compactPrompts: false,
            now: now
        )

        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let stamp = Self.filenameTimestamp(from: now)

        if !audioRefs.isEmpty || preferZip {
            let effectiveSnapshot = (snapshot ?? DiagnosticsConfigSnapshot(
                speechEngine: speechSummary,
                llmPreset: llmSummary
            )).sanitized(includePrompts: cfg.includePrompts)

            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            let configData = try encoder.encode(effectiveSnapshot)

            let cutoff = timeRange.cutoffDate(from: now)
            let filteredKB = cutoff.map { cut in keyboardEvents.filter { $0.timestamp >= cut } } ?? keyboardEvents
            let latestRawAudio = audioRefs.first(where: { $0.archivePath == "audio/raw.wav" })?.archivePath
                ?? audioRefs.first?.archivePath
            let extracted = Self.extractKeyboardEvalSamples(
                from: filteredKB,
                lang: effectiveSnapshot.mainLanguage,
                latestAudioFile: latestRawAudio,
                anonymize: anonymize
            )
            var samples = extracted.samples
            var redactions = extracted.redactions

            // Backfill structured HistoryEntry text when the user enabled text diagnostics
            // after reproducing an issue (so existing structured history isn't dropped).
            if cfg.includeTextContent && !recentHistoryEntries.isEmpty && !samples.isEmpty {
                let isoParser = ISO8601DateFormatter()
                isoParser.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
                let fallbackISO = ISO8601DateFormatter()
                var usedEntryIDs = Set<UUID>()
                for i in samples.indices {
                    guard samples[i].rawASR.isEmpty && samples[i].cleanedOutput.isEmpty else { continue }
                    guard let sampleDate = isoParser.date(from: samples[i].timestamp) ?? fallbackISO.date(from: samples[i].timestamp) else {
                        continue
                    }
                    if let match = recentHistoryEntries
                        .filter({ !usedEntryIDs.contains($0.id) && abs($0.date.timeIntervalSince(sampleDate)) <= 45 })
                        .min(by: { abs($0.date.timeIntervalSince(sampleDate)) < abs($1.date.timeIntervalSince(sampleDate)) }) {
                        usedEntryIDs.insert(match.id)
                        if anonymize {
                            let r1 = DiagnosticsRedactor.anonymize(match.speech)
                            let r2 = DiagnosticsRedactor.anonymize(match.result)
                            samples[i].rawASR = r1.text
                            samples[i].cleanedOutput = r2.text
                            for cat in r1.categories + r2.categories where !redactions.contains(cat) {
                                redactions.append(cat)
                            }
                        } else {
                            samples[i].rawASR = match.speech
                            samples[i].cleanedOutput = match.result
                        }
                    }
                }
            }

            let iso = ISO8601DateFormatter()
            iso.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
            let evalBundle = DiagnosticsEvalBundle(
                generatedAt: iso.string(from: now),
                appVersion: formattedVersion,
                osVersion: osVersion,
                speechSummary: speechSummary,
                llmSummary: llmSummary,
                anonymized: anonymize,
                redactions: redactions,
                samples: samples
            )
            let evalData = try encoder.encode(evalBundle)
            let exportedEvents: [DiagnosticsEvent] = {
                let matching = cutoff.map { cut in allEvents.filter { $0.timestamp >= cut } } ?? allEvents
                let source = matching.isEmpty ? Array(allEvents.suffix(50)) : matching
                guard anonymize else { return source }
                return source.map { ev in
                    DiagnosticsEvent(
                        id: ev.id,
                        timestamp: ev.timestamp,
                        category: ev.category,
                        name: ev.name,
                        durationMs: ev.durationMs,
                        fields: ev.fields.mapValues { DiagnosticsRedactor.anonymize($0).text }
                    )
                }
            }()
            let eventEncoder = JSONEncoder()
            eventEncoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            eventEncoder.dateEncodingStrategy = .iso8601
            let eventsData = try eventEncoder.encode(exportedEvents)

            var entries: [(name: String, data: Data)] = [
                ("report.txt", Data(report.utf8)),
                ("config.json", configData),
                ("events.json", eventsData),
                ("eval_samples.json", evalData),
            ]
            let telemetryRuns = queryTelemetryRuns(since: TelemetryTimeWindow.day7.cutoffDate(from: now), limit: 5000)
            let telemetryPayload = TelemetryAnalytics.makeExportPayload(runs: telemetryRuns, now: now)
            let telemetryEncoder = JSONEncoder()
            telemetryEncoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            telemetryEncoder.dateEncodingStrategy = .iso8601
            if let telemetryData = try? telemetryEncoder.encode(telemetryPayload) {
                entries.append(("performance_metrics.json", telemetryData))
            }
            if cfg.enabled {
                let resolvedTakeLogURL = takeLogURL ?? FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first?.appendingPathComponent("dictations.jsonl")
                if let resolvedTakeLogURL, let takeLogData = try? Data(contentsOf: resolvedTakeLogURL), !takeLogData.isEmpty {
                    entries.append(("dictations.jsonl", takeLogData))
                }
            }
            if let systemSnapshot, let sysData = try? encoder.encode(systemSnapshot) {
                entries.append(("system.json", sysData))
            }
            for artifact in crashArtifacts {
                entries.append((artifact.archivePath, artifact.data))
            }
            for ref in audioRefs {
                if let audioData = try? Data(contentsOf: ref.fileURL) {
                    entries.append((ref.archivePath, audioData))
                }
            }

            let zipURL = directory.appendingPathComponent("voxt-diagnostics-\(stamp).zip")
            try ZipArchive.write(entries: entries, to: zipURL, modified: now)
            return zipURL
        } else {
            let txtURL = directory.appendingPathComponent("voxt-diagnostics-\(stamp).txt")
            try Data(report.utf8).write(to: txtURL, options: .atomic)
            return txtURL
        }
    }

    private static func renderReport(
        cfg: DiagnosticsConfig,
        allEvents: [DiagnosticsEvent],
        audioRefs: [AudioSnapshotReference],
        appVersion: String,
        osVersion: String,
        speechEngine: String,
        llmPreset: String,
        keyboardEvents: [DictationChannel.KeyboardDiagnosticEntry],
        timeRange: DiagnosticsTimeRange,
        snapshot: DiagnosticsConfigSnapshot?,
        systemSnapshot: DiagnosticsSystemSnapshot?,
        crashArtifacts: [DiagnosticsCrashArtifact],
        anonymize: Bool,
        compactPrompts: Bool,
        now: Date
    ) -> String {
        let iso = ISO8601DateFormatter()
        iso.formatOptions = [.withInternetDateTime, .withFractionalSeconds]

        let cutoff = timeRange.cutoffDate(from: now)
        let filteredEvents: [DiagnosticsEvent]
        let filteredKeyboardEvents: [DictationChannel.KeyboardDiagnosticEntry]
        if let cutoff {
            filteredEvents = allEvents.filter { $0.timestamp >= cutoff }
            filteredKeyboardEvents = keyboardEvents.filter { $0.timestamp >= cutoff }
        } else {
            filteredEvents = allEvents
            filteredKeyboardEvents = keyboardEvents
        }

        let rangeLine: String
        if let cutoff {
            rangeLine = "Time Range: \(timeRange.rawValue) (since \(iso.string(from: cutoff)))"
        } else {
            rangeLine = "Time Range: \(timeRange.rawValue)"
        }

        var lines: [String] = [
            "Voxt iOS Diagnostics Report",
            "Generated: \(iso.string(from: now))",
            "App: \(appVersion)",
            "OS: \(osVersion)",
            "Speech: \(speechEngine) | LLM: \(llmPreset)",
            rangeLine,
            "Privacy: text=\(cfg.includeTextContent ? "on" : "redacted") prompts=\(cfg.includePrompts ? "on" : "redacted") audio=\(cfg.includeAudioDiagnostics ? "on" : "off") anonymized=\(anonymize ? "on" : "off")",
        ]

        if let sys = systemSnapshot {
            lines.append("")
            lines.append("--- System ---")
            lines.append(String(
                format: "device=%@ ram=%.1fGB disk=%.1fGB footprint=%.1fMB thermal=%@ lowPower=%@ previousUncleanExit=%@ history=%d unsent=%d",
                sys.deviceModel.isEmpty ? "unknown" : sys.deviceModel,
                sys.physicalMemoryGB,
                sys.availableDiskGB,
                sys.residentMemoryMB,
                sys.thermalState,
                sys.lowPowerMode ? "true" : "false",
                sys.previousUncleanExit ? "true" : "false",
                sys.historyCount,
                sys.unsentTakeCount
            ))
        }

        if let rawSnapshot = snapshot {
            let safe = rawSnapshot.sanitized(includePrompts: cfg.includePrompts)
            lines.append("")
            lines.append("--- Configuration Snapshot ---")
            lines.append("speech: engine=\(safe.speechEngine) preset=\(safe.speechPreset) model=\(safe.speechModel.isEmpty ? "(default)" : safe.speechModel) endpoint=\(safe.speechEndpoint.isEmpty ? "(default)" : safe.speechEndpoint)")
            lines.append("llm: preset=\(safe.llmPreset) model=\(safe.llmModel.isEmpty ? "(default)" : safe.llmModel) baseURL=\(safe.llmBaseURL.isEmpty ? "(default)" : safe.llmBaseURL)")
            let otherLangs = safe.otherLanguages.isEmpty ? "(none)" : safe.otherLanguages.joined(separator: ",")
            lines.append("languages: main=\(safe.mainLanguage.isEmpty ? "(auto)" : safe.mainLanguage) other=\(otherLangs)")
            let fmtSuffix = " omitTrailingPeriod=\(safe.transcribeOmitTrailingPeriod.map(String.init(describing:)) ?? "n/a") chineseSpacing=\(safe.transcribeChineseSpacing ?? "n/a")"
            lines.append("transcribe: cleanup=\(safe.transcribeCleanup) structure=\(safe.transcribeStructure)\(fmtSuffix)")
            lines.append("translate: cleanup=\(safe.translateCleanup) target=\(safe.translateTargetLanguage)")
            lines.append("dictionary: terms=\(safe.dictionaryTermCount)")
            lines.append("developer: liveStreaming=\(safe.liveStreamingEnabled) speculativeHeadStart=\(safe.speculativeHeadStartEnabled) predictedOutputs=\(safe.predictedOutputsEnabled) experimentalInKeyboardMic=\(safe.experimentalInKeyboardMic)")

            if let providers = safe.providers, !providers.isEmpty {
                let pDesc = providers.map { "\($0.id)(\($0.providerID),asr=\($0.supportsSpeech),llm=\($0.supportsLanguage),models=\($0.enabledModelCount))" }.joined(separator: ", ")
                lines.append("providers: \(pDesc)")
            }
            if let connectors = safe.connectors, !connectors.isEmpty {
                let cDesc = connectors.map { "\($0.id)(kind=\($0.kind),connected=\($0.connected),reconnect=\($0.needsReconnect),tool=\($0.defaultTool.isEmpty ? "none" : $0.defaultTool),tools=\($0.discoveredToolCount),dest=\($0.hasDestination))" }.joined(separator: ", ")
                lines.append("connectors: \(cDesc)")
            }

            if cfg.includePrompts {
                lines.append("")
                lines.append("--- Active Prompts ---")
                if compactPrompts {
                    let tLen = safe.transcribeSystemPrompt?.count ?? 0
                    let trLen = safe.translateSystemPrompt?.count ?? 0
                    lines.append("transcribeSystemPrompt: (default, \(tLen) chars; full text inside .zip config.json)")
                    lines.append("translateSystemPrompt: (default, \(trLen) chars; full text inside .zip config.json)")
                } else {
                    lines.append("transcribeSystemPrompt: \(safe.transcribeSystemPrompt.flatMap { $0.isEmpty ? nil : $0 } ?? "(default)")")
                    lines.append("translateSystemPrompt: \(safe.translateSystemPrompt.flatMap { $0.isEmpty ? nil : $0 } ?? "(default)")")
                }
                lines.append("customTranscribeRules: \(safe.customTranscribeRules.flatMap { $0.isEmpty ? nil : $0 } ?? "(none)")")
                lines.append("customTranslateRules: \(safe.customTranslateRules.flatMap { $0.isEmpty ? nil : $0 } ?? "(none)")")
            }
        }

        if cfg.includeAudioDiagnostics && !audioRefs.isEmpty {
            lines.append("")
            lines.append("--- Audio References ---")
            for ref in audioRefs {
                lines.append("- \(ref.archivePath) (bytes=\(ref.byteCount), captured=\(iso.string(from: ref.capturedAt)))")
            }
        }

        if !crashArtifacts.isEmpty {
            lines.append("")
            lines.append("--- Crash Diagnostics (\(crashArtifacts.count)) ---")
            for artifact in crashArtifacts {
                lines.append("- \(artifact.archivePath): \(artifact.summary)")
            }
        }

        lines.append("")
        let eventsToRender: [DiagnosticsEvent]
        if filteredEvents.isEmpty && !allEvents.isEmpty && cutoff != nil {
            eventsToRender = Array(allEvents.suffix(50))
            lines.append("Events (0 in \(timeRange.rawValue); showing latest \(eventsToRender.count) of \(allEvents.count) total):")
        } else {
            eventsToRender = filteredEvents
            lines.append("Events (\(filteredEvents.count)):")
        }
        for event in eventsToRender {
            var line = "[\(iso.string(from: event.timestamp))] [\(event.category.rawValue)] \(event.name)"
            if let ms = event.durationMs {
                line += " (\(ms)ms)"
            }
            if !event.fields.isEmpty {
                let pairs = event.fields.keys.sorted().map { k -> String in
                    let rawVal = event.fields[k] ?? ""
                    let val = anonymize ? DiagnosticsRedactor.anonymize(rawVal).text : rawVal
                    return "\(k)=\(val)"
                }.joined(separator: " ")
                line += " | \(pairs)"
            }
            lines.append(line)
        }

        if !filteredKeyboardEvents.isEmpty {
            lines.append("")
            lines.append("--- Keyboard Extension Diagnostics (\(filteredKeyboardEvents.count)) ---")
            for entry in filteredKeyboardEvents {
                let ts = iso.string(from: entry.timestamp)
                let detail = anonymize ? DiagnosticsRedactor.anonymize(entry.detail).text : entry.detail
                lines.append(detail.isEmpty ? "[\(ts)] \(entry.event)" : "[\(ts)] \(entry.event) | \(detail)")
            }
        }

        return lines.joined(separator: "\n")
    }

    private static func filenameTimestamp(from date: Date) -> String {
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.timeZone = TimeZone(secondsFromGMT: 0)
        formatter.dateFormat = "yyyyMMdd-HHmmss"
        return formatter.string(from: date)
    }

    static func sanitizeURLForDiagnostics(_ raw: String) -> String {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, var components = URLComponents(string: trimmed) else {
            return trimmed
        }
        components.user = nil
        components.password = nil
        if let items = components.queryItems {
            components.queryItems = items.map { item in
                if isSecretField(key: item.name.lowercased(), value: item.value ?? "") {
                    return URLQueryItem(name: item.name, value: "[REDACTED]")
                }
                return item
            }
        }
        return components.string ?? trimmed
    }

    private static let embeddedSecretSubstrings: [String] = [
        "bearer ",
        "refresh_token",
        "access_token",
        "client_secret",
    ]

    private static func cappedFieldValue(_ value: String) -> String {
        guard value.count > maxFieldValueLength else { return value }
        return String(value.prefix(maxFieldValueLength - 3)) + "..."
    }

    private static func containsEmbeddedSKToken(_ value: String) -> Bool {
        var searchStart = value.startIndex
        while let range = value.range(of: "sk-", options: [], range: searchStart..<value.endIndex) {
            let atBoundary: Bool
            if range.lowerBound == value.startIndex {
                atBoundary = true
            } else {
                let prev = value[value.index(before: range.lowerBound)]
                atBoundary = !(prev.isLetter || prev.isNumber)
            }
            if atBoundary {
                let suffix = value[range.upperBound...]
                if suffix.first.map({ $0.isLetter || $0.isNumber }) == true {
                    return true
                }
            }
            searchStart = range.upperBound
        }
        return false
    }

    private static func isSecretField(key: String, value: String) -> Bool {
        if secretFragments.contains(where: { key.contains($0) }) {
            return true
        }
        let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.hasPrefix("sk-") {
            return true
        }
        let lower = trimmed.lowercased()
        if embeddedSecretSubstrings.contains(where: { lower.contains($0) }) {
            return true
        }
        if containsEmbeddedSKToken(trimmed) {
            return true
        }
        return false
    }
}
