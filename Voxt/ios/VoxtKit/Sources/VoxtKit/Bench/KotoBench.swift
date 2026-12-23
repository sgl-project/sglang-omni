import Darwin
import Foundation
#if os(iOS)
import os
#endif

// MARK: - kotobench/1 JSON Schema (aligned with KotoTalk; zero KotoCore protocol changes)

public enum KotoBenchMode: String, Codable, Equatable, Sendable {
    case dictation
    case liveCaptions = "live_captions"
    case liveTranslate = "live_translate"
    case dspOnly = "dsp-only"
}

public struct KotoBenchStagesMs: Codable, Equatable, Sendable {
    public var audioCaptureReady: Double?
    public var asrFirstPartial: Double?
    public var asrFinal: Double?
    public var llmFirstToken: Double?
    public var llmDone: Double?
    public var uiOrLiveActivityRendered: Double?

    public init(
        audioCaptureReady: Double? = nil,
        asrFirstPartial: Double? = nil,
        asrFinal: Double? = nil,
        llmFirstToken: Double? = nil,
        llmDone: Double? = nil,
        uiOrLiveActivityRendered: Double? = nil
    ) {
        self.audioCaptureReady = audioCaptureReady
        self.asrFirstPartial = asrFirstPartial
        self.asrFinal = asrFinal
        self.llmFirstToken = llmFirstToken
        self.llmDone = llmDone
        self.uiOrLiveActivityRendered = uiOrLiveActivityRendered
    }

    enum CodingKeys: String, CodingKey {
        case audioCaptureReady = "audio_capture_ready"
        case asrFirstPartial = "asr_first_partial"
        case asrFinal = "asr_final"
        case llmFirstToken = "llm_first_token"
        case llmDone = "llm_done"
        case uiOrLiveActivityRendered = "ui_or_live_activity_rendered"
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(audioCaptureReady, forKey: .audioCaptureReady)
        try c.encode(asrFirstPartial, forKey: .asrFirstPartial)
        try c.encode(asrFinal, forKey: .asrFinal)
        try c.encode(llmFirstToken, forKey: .llmFirstToken)
        try c.encode(llmDone, forKey: .llmDone)
        try c.encode(uiOrLiveActivityRendered, forKey: .uiOrLiveActivityRendered)
    }
}

public struct KotoBenchUtterance: Codable, Equatable, Sendable {
    public var id: String
    public var t0Anchor: String
    public var stagesMs: KotoBenchStagesMs
    public var ttftMs: Double?
    public var ttfaMs: Double?
    public var audioDurationMs: Int
    public var renderedChars: Int
    public var committedRewrites: Int
    public var droppedFrames: Int?
    public var jankFrames: Int?

    public init(
        id: String,
        t0Anchor: String = "audio_end_or_first_voiced",
        stagesMs: KotoBenchStagesMs,
        ttftMs: Double?,
        ttfaMs: Double? = nil,
        audioDurationMs: Int,
        renderedChars: Int,
        committedRewrites: Int,
        droppedFrames: Int?,
        jankFrames: Int?
    ) {
        self.id = id
        self.t0Anchor = t0Anchor
        self.stagesMs = stagesMs
        self.ttftMs = ttftMs
        self.ttfaMs = ttfaMs
        self.audioDurationMs = audioDurationMs
        self.renderedChars = renderedChars
        self.committedRewrites = committedRewrites
        self.droppedFrames = droppedFrames
        self.jankFrames = jankFrames
    }

    enum CodingKeys: String, CodingKey {
        case id
        case t0Anchor = "t0_anchor"
        case stagesMs = "stages_ms"
        case ttftMs = "ttft_ms"
        case ttfaMs = "ttfa_ms"
        case audioDurationMs = "audio_duration_ms"
        case renderedChars = "rendered_chars"
        case committedRewrites = "committed_rewrites"
        case droppedFrames = "dropped_frames"
        case jankFrames = "jank_frames"
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(id, forKey: .id)
        try c.encode(t0Anchor, forKey: .t0Anchor)
        try c.encode(stagesMs, forKey: .stagesMs)
        try c.encode(ttftMs, forKey: .ttftMs)
        try c.encode(ttfaMs, forKey: .ttfaMs)
        try c.encode(audioDurationMs, forKey: .audioDurationMs)
        try c.encode(renderedChars, forKey: .renderedChars)
        try c.encode(committedRewrites, forKey: .committedRewrites)
        try c.encode(droppedFrames, forKey: .droppedFrames)
        try c.encode(jankFrames, forKey: .jankFrames)
    }
}

public struct KotoBenchMemory250ms: Codable, Equatable, Sendable {
    public var mainAppPhysFootprintPeakMB: Double?
    public var mainAppAvailableMinMB: Double?
    public var keyboardExtPhysFootprintPeakMB: Double?
    public var liveActivityExtPhysFootprintPeakMB: Double?
    public var thermalStateMax: String?

    public init(
        mainAppPhysFootprintPeakMB: Double? = nil,
        mainAppAvailableMinMB: Double? = nil,
        keyboardExtPhysFootprintPeakMB: Double? = nil,
        liveActivityExtPhysFootprintPeakMB: Double? = nil,
        thermalStateMax: String? = nil
    ) {
        self.mainAppPhysFootprintPeakMB = mainAppPhysFootprintPeakMB
        self.mainAppAvailableMinMB = mainAppAvailableMinMB
        self.keyboardExtPhysFootprintPeakMB = keyboardExtPhysFootprintPeakMB
        self.liveActivityExtPhysFootprintPeakMB = liveActivityExtPhysFootprintPeakMB
        self.thermalStateMax = thermalStateMax
    }

    enum CodingKeys: String, CodingKey {
        case mainAppPhysFootprintPeakMB = "main_app_phys_footprint_peak_mb"
        case mainAppAvailableMinMB = "main_app_available_min_mb"
        case keyboardExtPhysFootprintPeakMB = "keyboard_ext_phys_footprint_peak_mb"
        case liveActivityExtPhysFootprintPeakMB = "live_activity_ext_phys_footprint_peak_mb"
        case thermalStateMax = "thermal_state_max"
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(mainAppPhysFootprintPeakMB, forKey: .mainAppPhysFootprintPeakMB)
        try c.encode(mainAppAvailableMinMB, forKey: .mainAppAvailableMinMB)
        try c.encode(keyboardExtPhysFootprintPeakMB, forKey: .keyboardExtPhysFootprintPeakMB)
        try c.encode(liveActivityExtPhysFootprintPeakMB, forKey: .liveActivityExtPhysFootprintPeakMB)
        try c.encode(thermalStateMax, forKey: .thermalStateMax)
    }
}

public struct KotoBenchReport: Codable, Equatable, Sendable {
    public static let schemaVersion = "kotobench/1"
    public static let appIdentifier = "voxt-ios"

    public var schema: String
    public var app: String
    public var commit: String
    public var device: String
    public var mode: KotoBenchMode
    public var coldStartMs: Double?
    public var utterances: [KotoBenchUtterance]
    public var memory250ms: KotoBenchMemory250ms

    public init(
        commit: String,
        device: String,
        mode: KotoBenchMode,
        coldStartMs: Double?,
        utterances: [KotoBenchUtterance],
        memory250ms: KotoBenchMemory250ms
    ) {
        self.schema = Self.schemaVersion
        self.app = Self.appIdentifier
        self.commit = commit
        self.device = device
        self.mode = mode
        self.coldStartMs = coldStartMs
        self.utterances = utterances
        self.memory250ms = memory250ms
    }

    enum CodingKeys: String, CodingKey {
        case schema
        case app
        case commit
        case device
        case mode
        case coldStartMs = "cold_start_ms"
        case utterances
        case memory250ms = "memory_250ms"
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(schema, forKey: .schema)
        try c.encode(app, forKey: .app)
        try c.encode(commit, forKey: .commit)
        try c.encode(device, forKey: .device)
        try c.encode(mode, forKey: .mode)
        try c.encode(coldStartMs, forKey: .coldStartMs)
        try c.encode(utterances, forKey: .utterances)
        try c.encode(memory250ms, forKey: .memory250ms)
    }

    public func encodedJSON() throws -> Data {
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        return try enc.encode(self)
    }
}

// MARK: - Monotonic Stage Waterfall (DispatchTime.now().uptimeNanoseconds)

public struct KotoBenchWaterfall {
    public enum Stage: Hashable {
        case audioCaptureReady
        case asrFirstPartial
        case asrFinal
        case llmFirstToken
        case llmDone
        case uiOrLiveActivityRendered
    }

    private let nowNanoseconds: () -> UInt64
    private var t0Ns: UInt64?
    private var marks: [Stage: Double] = [:]

    public init(nowNanoseconds: @escaping () -> UInt64 = { DispatchTime.now().uptimeNanoseconds }) {
        self.nowNanoseconds = nowNanoseconds
    }

    public mutating func markT0() {
        t0Ns = nowNanoseconds()
        marks.removeAll(keepingCapacity: true)
    }

    public mutating func mark(_ stage: Stage) {
        guard let t0 = t0Ns else { return }
        let now = nowNanoseconds()
        let deltaNs = now >= t0 ? (now - t0) : 0
        marks[stage] = Self.roundMs(Double(deltaNs) / 1_000_000.0)
    }

    public func stagesMs() -> KotoBenchStagesMs {
        KotoBenchStagesMs(
            audioCaptureReady: marks[.audioCaptureReady],
            asrFirstPartial: marks[.asrFirstPartial],
            asrFinal: marks[.asrFinal],
            llmFirstToken: marks[.llmFirstToken],
            llmDone: marks[.llmDone],
            uiOrLiveActivityRendered: marks[.uiOrLiveActivityRendered]
        )
    }

    /// Time-to-first-token: prefers `llm_first_token` when LLM runs, falling back to `asr_first_partial`.
    public var ttftMs: Double? {
        marks[.llmFirstToken] ?? marks[.asrFirstPartial]
    }

    public static func roundMs(_ value: Double) -> Double {
        (value * 10.0).rounded() / 10.0
    }
}

// MARK: - Commit Horizon Anti-Cheating Guard

/// Verifies append-only Commit Horizon stability: once text is committed, it must never be
/// rewritten, mutated, or truncated on subsequent updates.
public struct KotoBenchCommitHorizonGuard: Sendable {
    private var lastCommitted = ""
    public private(set) var committedRewrites: Int = 0

    public init() {}

    public mutating func observe(committedPrefix: String) {
        if !lastCommitted.isEmpty && !committedPrefix.hasPrefix(lastCommitted) {
            committedRewrites += 1
        }
        lastCommitted = committedPrefix
    }
}

// MARK: - 250ms Real Physical Footprint & Thermal Sampler

public final class KotoBenchMemorySampler: @unchecked Sendable {
    public struct Snapshot: Equatable, Sendable {
        public let peakPhysFootprintMB: Double?
        public let minAvailableMemoryMB: Double?
        public let thermalStateMax: String?
        public let sampleCount: Int
    }

    private let intervalMs: Int
    private let lock = NSLock()
    private var timer: DispatchSourceTimer?
    private var peakFootprintMB: Double?
    private var minAvailableMB: Double?
    private var maxThermalRank: Int = -1
    private var sampleCount: Int = 0

    public init(intervalMs: Int = 250) {
        self.intervalMs = max(10, intervalMs)
    }

    public func start() {
        sampleOnce()
        let queue = DispatchQueue(label: "io.voxt.kotobench.memory", qos: .utility)
        let source = DispatchSource.makeTimerSource(queue: queue)
        source.schedule(deadline: .now() + .milliseconds(intervalMs), repeating: .milliseconds(intervalMs))
        source.setEventHandler { [weak self] in
            self?.sampleOnce()
        }
        lock.withLock {
            timer?.cancel()
            timer = source
        }
        source.resume()
    }

    public func stop() -> Snapshot {
        sampleOnce()
        let activeTimer: DispatchSourceTimer? = lock.withLock {
            let t = timer
            timer = nil
            return t
        }
        activeTimer?.cancel()
        return lock.withLock {
            Snapshot(
                peakPhysFootprintMB: peakFootprintMB.map { KotoBenchWaterfall.roundMs($0) },
                minAvailableMemoryMB: minAvailableMB.map { KotoBenchWaterfall.roundMs($0) },
                thermalStateMax: maxThermalRank >= 0 ? Self.thermalLabel(forRank: maxThermalRank) : nil,
                sampleCount: sampleCount
            )
        }
    }

    public func sampleOnce() {
        let footprint = Self.currentPhysFootprintMB()
        let avail = Self.currentAvailableMemoryMB()
        let rank = Self.thermalRank(ProcessInfo.processInfo.thermalState)
        lock.withLock {
            sampleCount += 1
            if let footprint {
                peakFootprintMB = peakFootprintMB.map { max($0, footprint) } ?? footprint
            }
            if let avail {
                minAvailableMB = minAvailableMB.map { min($0, avail) } ?? avail
            }
            if rank > maxThermalRank {
                maxThermalRank = rank
            }
        }
    }

    public static func currentPhysFootprintMB() -> Double? {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let kr = withUnsafeMutablePointer(to: &info) { ptr in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { intPtr in
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), intPtr, &count)
            }
        }
        guard kr == KERN_SUCCESS, info.phys_footprint > 0 else { return nil }
        return Double(info.phys_footprint) / (1024.0 * 1024.0)
    }

    public static func currentAvailableMemoryMB() -> Double? {
        #if os(iOS)
        let bytes = os_proc_available_memory()
        guard bytes > 0 else { return nil }
        return Double(bytes) / (1024.0 * 1024.0)
        #else
        return nil
        #endif
    }

    private static func thermalRank(_ state: ProcessInfo.ThermalState) -> Int {
        switch state {
        case .nominal: return 0
        case .fair: return 1
        case .serious: return 2
        case .critical: return 3
        @unknown default: return 0
        }
    }

    private static func thermalLabel(forRank rank: Int) -> String {
        switch rank {
        case 0: return "nominal"
        case 1: return "fair"
        case 2: return "serious"
        default: return "critical"
        }
    }
}

// MARK: - Mechanical Redline Validator & Fixture Support

public enum KotoBenchRedlines {
    public static let keyboardExtMaxMB: Double = 45.0
    public static let liveActivityExtMaxMB: Double = 25.0
    public static let mainAppMaxMB: Double = 2400.0
    public static let mainAppNonANEMaxMB: Double = 600.0

    public static func validate(
        _ report: KotoBenchReport,
        expectedTokensByID: [String: [String]] = [:],
        renderedTextByID: [String: String] = [:],
        mainAppLimitMB: Double? = nil
    ) -> [String] {
        var violations: [String] = []
        if report.schema != KotoBenchReport.schemaVersion {
            violations.append("schema mismatch: expected \(KotoBenchReport.schemaVersion), got \(report.schema)")
        }
        for u in report.utterances {
            if u.committedRewrites != 0 {
                violations.append("\(u.id): committed_rewrites=\(u.committedRewrites) (must be 0)")
            }
            if let dropped = u.droppedFrames, dropped != 0 {
                violations.append("\(u.id): dropped_frames=\(dropped) (must be 0)")
            }
            if let jank = u.jankFrames, jank != 0 {
                violations.append("\(u.id): jank_frames=\(jank) (must be 0)")
            }
            if report.mode == .dspOnly {
                if u.stagesMs.audioCaptureReady == nil {
                    violations.append("\(u.id): dsp-only run missing audio_capture_ready timing")
                }
                if let asrFinal = u.stagesMs.asrFinal {
                    violations.append("\(u.id): dsp-only run must leave asr_final null (got \(asrFinal))")
                }
                if let llmDone = u.stagesMs.llmDone {
                    violations.append("\(u.id): dsp-only run must leave llm_done null (got \(llmDone))")
                }
            } else {
                if u.renderedChars <= 0 {
                    violations.append("\(u.id): rendered_chars=\(u.renderedChars) (truncated/empty)")
                }
                if u.stagesMs.asrFinal == nil && u.stagesMs.asrFirstPartial == nil {
                    violations.append("\(u.id): \(report.mode.rawValue) run missing ASR stage timing")
                }
                if let expected = expectedTokensByID[u.id], let rendered = renderedTextByID[u.id] {
                    for token in expected where !rendered.localizedCaseInsensitiveContains(token) {
                        violations.append("\(u.id): missing expected token '\(token)' in rendered output")
                    }
                }
            }
        }
        let effectiveMainLimit = mainAppLimitMB ?? (report.mode == .dspOnly ? mainAppNonANEMaxMB : mainAppMaxMB)
        if let mainMB = report.memory250ms.mainAppPhysFootprintPeakMB, mainMB > effectiveMainLimit {
            violations.append("main_app_phys_footprint_peak_mb=\(mainMB) MB exceeds redline <= \(effectiveMainLimit) MB")
        }
        if let kb = report.memory250ms.keyboardExtPhysFootprintPeakMB, kb >= keyboardExtMaxMB {
            violations.append("keyboard_ext_phys_footprint_peak_mb=\(kb) MB exceeds redline < \(keyboardExtMaxMB) MB")
        }
        if let la = report.memory250ms.liveActivityExtPhysFootprintPeakMB, la >= liveActivityExtMaxMB {
            violations.append("live_activity_ext_phys_footprint_peak_mb=\(la) MB exceeds hard redline < \(liveActivityExtMaxMB) MB")
        }
        if let thermal = report.memory250ms.thermalStateMax?.lowercased(),
           thermal == "serious" || thermal == "critical" {
            violations.append("thermal_state_max=\(thermal) breaches thermal redline (must be nominal or fair)")
        }
        return violations
    }
}

public struct KotoBenchFixtureManifest: Codable, Equatable, Sendable {
    public struct Item: Codable, Equatable, Sendable {
        public let id: String
        public let category: String
        public let lang: String
        public let file: String
        public let audioDurationMs: Int
        public let bytes: Int
        public let reference: String
        public let mustContain: [String]

        enum CodingKeys: String, CodingKey {
            case id, category, lang, file, bytes, reference
            case audioDurationMs = "audio_duration_ms"
            case mustContain = "must_contain"
        }
    }

    public let schema: String
    public let sampleRateHz: Int
    public let channels: Int
    public let bitDepth: Int
    public let utterances: [Item]

    enum CodingKeys: String, CodingKey {
        case schema, channels, utterances
        case sampleRateHz = "sample_rate_hz"
        case bitDepth = "bit_depth"
    }
}

public enum KotoBenchWAV {
    public enum WAVError: Error, LocalizedError {
        case invalidHeader
        case missingDataChunk

        public var errorDescription: String? {
            switch self {
            case .invalidHeader: return "Invalid RIFF/WAVE header"
            case .missingDataChunk: return "Missing PCM data chunk in WAV"
            }
        }
    }

    public static func extractPCM16Mono16k(from wav: Data) throws -> Data {
        guard wav.count >= 44,
              String(decoding: wav[0..<4], as: UTF8.self) == "RIFF",
              String(decoding: wav[8..<12], as: UTF8.self) == "WAVE" else {
            throw WAVError.invalidHeader
        }
        var idx = 12
        while idx + 8 <= wav.count {
            let chunkID = String(decoding: wav[idx..<(idx + 4)], as: UTF8.self)
            let chunkSize = Int(wav.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: idx + 4, as: UInt32.self) })
            let dataStart = idx + 8
            if chunkID == "data" {
                let dataEnd = min(wav.count, dataStart + chunkSize)
                return wav.subdata(in: dataStart..<dataEnd)
            }
            idx = dataStart + chunkSize + (chunkSize % 2)
        }
        throw WAVError.missingDataChunk
    }
}
