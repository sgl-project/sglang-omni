import Foundation

/// Execution path family shared by single-entry History cards and aggregated diagnostics cards.
public enum PerformancePathKind: String, Codable, Equatable, Sendable {
    case remote
    case local
}

/// Statistic selector for aggregated timing breakdowns (orthogonal to time window).
public enum PerformanceStatMode: Equatable, Hashable, Sendable {
    case avg
    case percentile(Int)

    public var clampedPercentile: Int? {
        switch self {
        case .avg:
            return nil
        case .percentile(let raw):
            return min(max(raw, 50), 99)
        }
    }

    public var shortLabel: String {
        switch self {
        case .avg:
            return "Avg"
        case .percentile(let p):
            return "P\(min(max(p, 50), 99))"
        }
    }

    public static let quickPresets: [PerformanceStatMode] = [
        .avg,
        .percentile(50),
        .percentile(75),
        .percentile(90),
        .percentile(95),
        .percentile(99),
    ]
}

/// Canonical sub-stage identifiers in display order across both single-entry and summary cards.
public enum PerformanceSubStageKind: String, Codable, Equatable, Hashable, Sendable, CaseIterable {
    // Remote ASR
    case encode
    case asrConnect
    case asrUpload
    case asrServerWait
    case asrReceive
    // Local ANE ASR
    case asrLoad
    case asrAcousticEncode
    case asrPrefill
    case asrDecode
    // Remote LLM
    case llmConnect
    case llmFirstToken
    case llmStream
    // Local ANE LLM
    case llmSwapLoad
    case llmPrefill
    case llmDecode

    public static let remoteASROrder: [PerformanceSubStageKind] = [
        .encode, .asrConnect, .asrUpload, .asrServerWait, .asrReceive,
    ]
    public static let localASROrder: [PerformanceSubStageKind] = [
        .asrLoad, .asrAcousticEncode, .asrPrefill, .asrDecode,
    ]
    public static let remoteLLMOrder: [PerformanceSubStageKind] = [
        .llmConnect, .llmFirstToken, .llmStream,
    ]
    public static let localLLMOrder: [PerformanceSubStageKind] = [
        .llmSwapLoad, .llmPrefill, .llmDecode,
    ]
}

/// One measured (or aggregated) sub-stage duration row.
public struct PerformanceSubStageMetric: Codable, Equatable, Sendable, Identifiable {
    public var id: String { kind.rawValue }
    public var kind: PerformanceSubStageKind
    public var ms: Int
    /// Optional status cue such as `"reused"` (0 ms keep-alive hit) or `"warm"` (resident ANE model).
    public var state: String?

    public init(kind: PerformanceSubStageKind, ms: Int, state: String? = nil) {
        self.kind = kind
        self.ms = max(0, ms)
        self.state = state
    }
}

/// Single shared timing-breakdown schema powering BOTH HistoryDetail (single run)
/// and Settings -> Performance & diagnostics (window aggregation).
public struct PerformanceStageBreakdown: Codable, Equatable, Sendable {
    public var pathKind: PerformancePathKind
    /// `"swift_hpf_norm"` (in-keyboard Swift 100 Hz HPF + soft norm) or `"go_rnnoise"` (main app Go core).
    public var dspEngine: String?
    public var dspMs: Int?
    public var asrMs: Int?
    public var llmMs: Int?
    public var asrSubStages: [PerformanceSubStageMetric]
    public var llmSubStages: [PerformanceSubStageMetric]
    public var uploadBytes: Int?
    public var audioCodec: String?
    public var asrConnectionReused: Bool?
    public var llmConnectionReused: Bool?
    public var asrColdLoad: Bool?
    public var llmSwapLoad: Bool?
    public var tokPerSec: Double?
    public var rtf: Double?

    public init(
        pathKind: PerformancePathKind,
        dspEngine: String? = nil,
        dspMs: Int? = nil,
        asrMs: Int? = nil,
        llmMs: Int? = nil,
        asrSubStages: [PerformanceSubStageMetric] = [],
        llmSubStages: [PerformanceSubStageMetric] = [],
        uploadBytes: Int? = nil,
        audioCodec: String? = nil,
        asrConnectionReused: Bool? = nil,
        llmConnectionReused: Bool? = nil,
        asrColdLoad: Bool? = nil,
        llmSwapLoad: Bool? = nil,
        tokPerSec: Double? = nil,
        rtf: Double? = nil
    ) {
        self.pathKind = pathKind
        self.dspEngine = dspEngine
        self.dspMs = dspMs.map { max(0, $0) }
        self.asrMs = asrMs.map { max(0, $0) }
        self.llmMs = llmMs.map { max(0, $0) }
        self.asrSubStages = asrSubStages
        self.llmSubStages = llmSubStages
        self.uploadBytes = uploadBytes.map { max(0, $0) }
        self.audioCodec = audioCodec
        self.asrConnectionReused = asrConnectionReused
        self.llmConnectionReused = llmConnectionReused
        self.asrColdLoad = asrColdLoad
        self.llmSwapLoad = llmSwapLoad
        self.tokPerSec = tokPerSec
        self.rtf = rtf
    }

    /// Builds honest HTTP sub-stage metrics directly from `URLSessionTaskTransactionMetrics` values.
    public static func httpSubStages(
        dnsMs: Int = 0,
        connectMs: Int = 0,
        uploadMs: Int? = nil,
        serverWaitMs: Int? = nil,
        receiveMs: Int? = nil,
        reusedConnection: Bool? = nil,
        encodeMs: Int? = nil,
        isLLM: Bool
    ) -> [PerformanceSubStageMetric] {
        var rows: [PerformanceSubStageMetric] = []
        if !isLLM, let encodeMs {
            rows.append(PerformanceSubStageMetric(kind: .encode, ms: max(0, encodeMs)))
        }
        let handshake = max(0, dnsMs) + max(0, connectMs)
        if reusedConnection == true {
            rows.append(PerformanceSubStageMetric(kind: isLLM ? .llmConnect : .asrConnect, ms: 0, state: "reused"))
        } else if reusedConnection != nil || handshake > 0 {
            rows.append(PerformanceSubStageMetric(kind: isLLM ? .llmConnect : .asrConnect, ms: handshake))
        }
        if !isLLM, let uploadMs {
            rows.append(PerformanceSubStageMetric(kind: .asrUpload, ms: max(0, uploadMs)))
        }
        if let serverWaitMs {
            rows.append(PerformanceSubStageMetric(kind: isLLM ? .llmFirstToken : .asrServerWait, ms: max(0, serverWaitMs)))
        }
        if let receiveMs {
            rows.append(PerformanceSubStageMetric(kind: isLLM ? .llmStream : .asrReceive, ms: max(0, receiveMs)))
        }
        return rows
    }
}

/// Honest per-request HTTP timing snapshot extracted from `URLSessionTaskTransactionMetrics`.
public struct HTTPStageTimingSnapshot: Equatable, Sendable {
    public var dnsMs: Int
    public var connectMs: Int
    public var uploadMs: Int?
    public var serverWaitMs: Int?
    public var receiveMs: Int?
    public var reusedConnection: Bool?
    public var uploadBytes: Int?

    public init(
        dnsMs: Int = 0,
        connectMs: Int = 0,
        uploadMs: Int? = nil,
        serverWaitMs: Int? = nil,
        receiveMs: Int? = nil,
        reusedConnection: Bool? = nil,
        uploadBytes: Int? = nil
    ) {
        self.dnsMs = max(0, dnsMs)
        self.connectMs = max(0, connectMs)
        self.uploadMs = uploadMs.map { max(0, $0) }
        self.serverWaitMs = serverWaitMs.map { max(0, $0) }
        self.receiveMs = receiveMs.map { max(0, $0) }
        self.reusedConnection = reusedConnection
        self.uploadBytes = uploadBytes.map { max(0, $0) }
    }

    public func subStages(encodeMs: Int? = nil, isLLM: Bool) -> [PerformanceSubStageMetric] {
        PerformanceStageBreakdown.httpSubStages(
            dnsMs: dnsMs,
            connectMs: connectMs,
            uploadMs: uploadMs,
            serverWaitMs: serverWaitMs,
            receiveMs: receiveMs,
            reusedConnection: reusedConnection,
            encodeMs: encodeMs,
            isLLM: isLLM
        )
    }
}

#if !os(Linux)
/// Thread-safe `URLSessionTaskDelegate` collecting exact transaction timings for one HTTP call.
public final class HTTPStageMetricsCollector: NSObject, URLSessionTaskDelegate, @unchecked Sendable {
    private let lock = NSLock()
    private var latest: HTTPStageTimingSnapshot?

    public override init() {
        super.init()
    }

    public func snapshot() -> HTTPStageTimingSnapshot? {
        lock.withLock { latest }
    }

    private static func msBetween(_ start: Date?, _ end: Date?) -> Int? {
        guard let start, let end else { return nil }
        let delta = end.timeIntervalSince(start) * 1000.0
        guard delta.isFinite else { return nil }
        return max(0, Int(delta.rounded()))
    }

    public func urlSession(
        _ session: URLSession,
        task: URLSessionTask,
        didFinishCollecting metrics: URLSessionTaskMetrics
    ) {
        let candidates = metrics.transactionMetrics.filter { $0.resourceFetchType != .localCache }
        guard let tx = candidates.last ?? metrics.transactionMetrics.last else { return }
        let reused = tx.isReusedConnection
        let dnsMs = reused ? 0 : (Self.msBetween(tx.domainLookupStartDate, tx.domainLookupEndDate) ?? 0)
        let connectMs = reused ? 0 : (Self.msBetween(tx.connectStartDate, tx.connectEndDate) ?? 0)
        let uploadMs = Self.msBetween(tx.requestStartDate, tx.requestEndDate)
        let serverWaitMs = Self.msBetween(tx.requestEndDate, tx.responseStartDate)
        let receiveMs = Self.msBetween(tx.responseStartDate, tx.responseEndDate)
        let sentBytes = tx.countOfRequestBodyBytesSent > 0 ? Int(tx.countOfRequestBodyBytesSent) : nil
        let snap = HTTPStageTimingSnapshot(
            dnsMs: dnsMs,
            connectMs: connectMs,
            uploadMs: uploadMs,
            serverWaitMs: serverWaitMs,
            receiveMs: receiveMs,
            reusedConnection: reused,
            uploadBytes: sentBytes
        )
        lock.withLock {
            latest = snap
        }
    }
}
#endif
