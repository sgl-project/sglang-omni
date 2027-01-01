import Combine
import Foundation
import VoxtBridge
#if os(iOS)
import UIKit
#endif

/// Consolidated metrics for the most recent `Qwen3ASRANESpeechEngine` run (batch or incremental stream),
/// consumed by `VoiceSession` to persist per-entry History performance metrics.
public struct Qwen3ASRANERunSummary: Equatable, Sendable {
    public let path: String
    public let chunks: Int
    public let tokPerSec: Double?
    public let rtf: Double?
    public let ttftMs: Int?
    public let loadMs: Int?
    public let wasColdLoad: Bool
    public let encodeMs: Int?
    public let prefillMs: Int?
    public let decodeMs: Int?

    public init(
        path: String,
        chunks: Int,
        tokPerSec: Double?,
        rtf: Double?,
        ttftMs: Int?,
        loadMs: Int? = nil,
        wasColdLoad: Bool = false,
        encodeMs: Int? = nil,
        prefillMs: Int? = nil,
        decodeMs: Int? = nil
    ) {
        self.path = path
        self.chunks = chunks
        self.tokPerSec = tokPerSec
        self.rtf = rtf
        self.ttftMs = ttftMs
        self.loadMs = loadMs
        self.wasColdLoad = wasColdLoad
        self.encodeMs = encodeMs
        self.prefillMs = prefillMs
        self.decodeMs = decodeMs
    }
}

/// Pause-triggered incremental audio chunker for `Qwen3-ASR 1.7B (ANE)`.
///
/// Buffers 16 kHz mono Float samples while the user speaks, tracks an adaptive ambient noise floor,
/// and seals a chunk when either:
/// - a natural breath pause (>= `pauseDurationSeconds`) occurs after `minChunkSeconds` (5.5 s), or
/// - buffered audio reaches `maxChunkSeconds` (13.5 s), cutting at the lowest-energy 100 ms window
///   in the trailing 3.0 s so chunks never overflow ANE's `CAP = 512` host-KV window.
///
/// Short dictations (< 5.5 s) emit zero mid-recording chunks (0x overhead) and decode once at Stop.
public struct Qwen3ASRANEPauseChunker: Sendable {
    public static let defaultSampleRate: Int = 16_000
    public static let defaultMinChunkSeconds: Double = 5.5
    /// Preferred single-window ceiling matching Qwen3-ASR's fixed 8.0 s Core ML encoder window.
    /// Chunker prefers cutting at a natural breath pause inside `5.5–8.0 s` so ~90% of chunks fit
    /// in a single encoder pass instead of triggering a wasted 2nd 8 s encoder pass.
    public static let defaultPreferredWindowSeconds: Double = 8.0
    public static let defaultMaxChunkSeconds: Double = 13.5
    public static let defaultPauseDurationSeconds: Double = 0.40
    public static let defaultSearchSeconds: Double = 3.0

    private let sampleRate: Int
    private let frameSize: Int // 20 ms
    private let minChunkSamples: Int
    private let preferredWindowStartSamples: Int
    private let preferredWindowSamples: Int
    private let maxChunkSamples: Int
    private let requiredQuietFrames: Int
    private let shortPauseQuietFrames: Int
    private let searchSamples: Int

    private var buffer: [Float] = []
    private var scannedOffset: Int = 0
    private var quietFrameStreak: Int = 0
    private var lastShortPauseCut: Int?
    private var noiseFloorRMS: Float = 0.002
    private var speechPeakRMS: Float = 0.002
    private var hasEnergyEstimate: Bool = false

    public init(
        sampleRate: Int = defaultSampleRate,
        minChunkSeconds: Double = defaultMinChunkSeconds,
        preferredWindowSeconds: Double = defaultPreferredWindowSeconds,
        maxChunkSeconds: Double = defaultMaxChunkSeconds,
        pauseDurationSeconds: Double = defaultPauseDurationSeconds,
        searchSeconds: Double = defaultSearchSeconds
    ) {
        self.sampleRate = max(1, sampleRate)
        self.frameSize = max(1, self.sampleRate / 50) // 20 ms
        self.minChunkSamples = max(self.frameSize, Int((minChunkSeconds * Double(self.sampleRate)).rounded()))
        self.maxChunkSamples = max(self.minChunkSamples + self.frameSize, Int((maxChunkSeconds * Double(self.sampleRate)).rounded()))
        let prefSamples = Int((preferredWindowSeconds * Double(self.sampleRate)).rounded())
        self.preferredWindowSamples = min(self.maxChunkSamples, max(self.minChunkSamples, prefSamples))
        // In the final 1.2 s before the 8.0 s encoder boundary (6.8–8.0 s), accept shorter natural
        // breath pauses (~0.20 s) immediately; earlier brief pauses in 5.5–6.8 s are remembered
        // and used retroactively if speech would otherwise cross 8.0 s.
        let eagerLeadSamples = Int((1.2 * Double(self.sampleRate)).rounded())
        self.preferredWindowStartSamples = max(self.minChunkSamples, self.preferredWindowSamples - eagerLeadSamples)
        let frameDur = Double(self.frameSize) / Double(self.sampleRate)
        self.requiredQuietFrames = max(1, Int((pauseDurationSeconds / frameDur).rounded()))
        self.shortPauseQuietFrames = max(1, self.requiredQuietFrames / 2)
        self.searchSamples = min(self.maxChunkSamples / 2, Int((searchSeconds * Double(self.sampleRate)).rounded()))
    }

    /// Appends live 16 kHz samples and returns zero or more sealed chunks ready for serial ANE decoding.
    /// Guarantees lossless preservation: `sum(emitted) + flushRemaining() == total appended`.
    public mutating func append(_ samples: ArraySlice<Float>) -> [[Float]] {
        guard !samples.isEmpty else { return [] }
        buffer.append(contentsOf: samples)
        var emitted: [[Float]] = []

        while true {
            var didCut = false
            while scannedOffset + frameSize <= buffer.count {
                let rms = frameRMS(start: scannedOffset, length: frameSize)
                if !hasEnergyEstimate {
                    noiseFloorRMS = rms
                    speechPeakRMS = rms
                    hasEnergyEstimate = true
                } else {
                    // Track lower noise floor envelope (fast downward, very slow upward)
                    // and upper speech envelope (fast upward, slow downward) for scale-invariant pause detection
                    // across -55 dB whispers, normal speech, KTV (-31 dB), and subway (-27 dB) noise.
                    let floorAlpha: Float = rms < noiseFloorRMS ? 0.20 : 0.003
                    noiseFloorRMS = noiseFloorRMS + floorAlpha * (rms - noiseFloorRMS)

                    let peakAlpha: Float = rms > speechPeakRMS ? 0.25 : 0.006
                    speechPeakRMS = max(noiseFloorRMS, speechPeakRMS + peakAlpha * (rms - speechPeakRMS))
                }

                let hasDynamicContrast = speechPeakRMS > max(noiseFloorRMS * 1.45, 0.0004)
                let pauseThreshold = noiseFloorRMS + 0.22 * (speechPeakRMS - noiseFloorRMS)
                let isPauseFrame = hasDynamicContrast && rms <= pauseThreshold
                if isPauseFrame {
                    quietFrameStreak += 1
                } else {
                    quietFrameStreak = 0
                }
                scannedOffset += frameSize

                // Record brief natural breath pauses inside 5.5–8.0 s so we can fit cleanly
                // inside a single 8 s Core ML encoder window.
                if scannedOffset >= minChunkSamples
                    && scannedOffset <= preferredWindowSamples
                    && quietFrameStreak >= shortPauseQuietFrames {
                    lastShortPauseCut = scannedOffset
                }

                let inEagerSingleWindowZone = scannedOffset >= preferredWindowStartSamples
                    && scannedOffset <= preferredWindowSamples
                let neededQuietFrames = inEagerSingleWindowZone ? shortPauseQuietFrames : requiredQuietFrames

                if scannedOffset >= minChunkSamples && quietFrameStreak >= neededQuietFrames {
                    let cut = scannedOffset
                    emitted.append(Array(buffer[0..<cut]))
                    buffer.removeFirst(cut)
                    scannedOffset = 0
                    quietFrameStreak = 0
                    lastShortPauseCut = nil
                    didCut = true
                    break
                }

                // If crossing the 8.0 s single-encoder-window boundary and a natural brief pause
                // occurred inside 5.5–8.0 s, seal at that pause to avoid a wasted 2nd 8 s encoder pass.
                if scannedOffset >= preferredWindowSamples, let shortCut = lastShortPauseCut {
                    emitted.append(Array(buffer[0..<shortCut]))
                    buffer.removeFirst(shortCut)
                    scannedOffset = 0
                    quietFrameStreak = 0
                    lastShortPauseCut = nil
                    didCut = true
                    break
                }

                if scannedOffset >= maxChunkSamples {
                    let cut = lowestEnergyCutIndex(upTo: maxChunkSamples)
                    emitted.append(Array(buffer[0..<cut]))
                    buffer.removeFirst(cut)
                    scannedOffset = 0
                    quietFrameStreak = 0
                    lastShortPauseCut = nil
                    didCut = true
                    break
                }
            }
            if !didCut { break }
        }
        return emitted
    }

    /// Flushes all remaining buffered audio at recording Stop.
    public mutating func flushRemaining() -> [Float] {
        guard !buffer.isEmpty else { return [] }
        let tail = buffer
        buffer.removeAll(keepingCapacity: false)
        scannedOffset = 0
        quietFrameStreak = 0
        lastShortPauseCut = nil
        return tail
    }

    private func frameRMS(start: Int, length: Int) -> Float {
        var sumSq: Float = 0
        for i in start..<(start + length) {
            let s = buffer[i]
            sumSq += s * s
        }
        return sqrt(sumSq / Float(max(1, length)))
    }

    private func lowestEnergyCutIndex(upTo hardEnd: Int) -> Int {
        let windowSize = max(1, sampleRate / 10) // 100 ms
        let searchStart = max(windowSize, hardEnd - searchSamples)
        var bestCut = hardEnd
        var bestEnergy = Float.greatestFiniteMagnitude
        var cursor = searchStart
        while cursor + windowSize <= hardEnd {
            var energy: Float = 0
            for i in cursor..<(cursor + windowSize) {
                let s = buffer[i]
                energy += s * s
            }
            if energy < bestEnergy {
                bestEnergy = energy
                bestCut = cursor + windowSize / 2
            }
            cursor += windowSize / 2
        }
        return min(max(1, bestCut), buffer.count)
    }
}

/// Serial (concurrency = 1) pause-triggered incremental ANE streaming session.
///
/// Decodes sealed speech clauses in the background while the user keeps talking so Stop only waits
/// for the final short tail (< 6 s), while emitting strictly monotonic live partials
/// (`committed_rewrites == 0`) that also unlock `SpeculativeHeadStart`.
public final class Qwen3ASRANEStreamingSession: StreamingSpeechSession, @unchecked Sendable {
    public typealias ChunkCleaner = @Sendable (_ chunk: [Float]) async -> (samples: [Float], report: AudioCleanReport?)
    public typealias ChunkDecoder = @Sendable (_ chunk: [Float]) async throws -> (text: String, telemetry: Qwen3ASRANETelemetry?)
    public typealias CompletionHook = @Sendable (
        _ totalAudioSeconds: Double,
        _ tailWallMs: Double,
        _ chunks: Int,
        _ telemetries: [Qwen3ASRANETelemetry]
    ) -> Void

    /// Minimum trailing splinter duration (seconds) worth running through DSP + ANE on Stop.
    /// Avoids wasting an ANE prefill on 30 ms trailing splinters right after a pause cut.
    public static let minTrailingChunkSeconds: Double = 0.18

    private let language: String?
    private let chunkCleaner: ChunkCleaner?
    private let decodeChunk: ChunkDecoder
    private let onComplete: CompletionHook?

    private let lock = NSLock()
    private var chunker: Qwen3ASRANEPauseChunker
    private var onPartial: (@Sendable (String) -> Void)?
    private var committedParts: [String] = []
    private var telemetries: [Qwen3ASRANETelemetry] = []
    private var aggregatedAudioReport: AudioCleanReport?
    private var totalDSPProcessMs: Double = 0
    private var totalAppendedSamples: Int = 0
    private var decodedChunkCount: Int = 0
    private var cancelled: Bool = false
    private var activeChain: Task<Void, Error>?

    public var latestAudioReport: AudioCleanReport? {
        lock.withLock { aggregatedAudioReport }
    }

    public init(
        language: String?,
        chunker: Qwen3ASRANEPauseChunker = Qwen3ASRANEPauseChunker(),
        chunkCleaner: ChunkCleaner? = nil,
        decodeChunk: @escaping ChunkDecoder,
        onComplete: CompletionHook? = nil
    ) {
        self.language = language
        self.chunker = chunker
        self.chunkCleaner = chunkCleaner
        self.decodeChunk = decodeChunk
        self.onComplete = onComplete
    }

    public func setPartialHandler(_ onPartial: @escaping @Sendable (String) -> Void) {
        lock.withLock {
            self.onPartial = onPartial
        }
    }

    public func append(_ samples: ArraySlice<Float>) async throws {
        guard !samples.isEmpty else { return }
        let sealedChunks: [[Float]] = lock.withLock {
            guard !cancelled else { return [] }
            totalAppendedSamples += samples.count
            return chunker.append(samples)
        }
        for chunk in sealedChunks {
            enqueueDecode(chunk, emitPartial: true, isTail: false)
        }
    }

    public func finish() async throws -> String {
        let stopStart = CFAbsoluteTimeGetCurrent()
        let remaining: [Float] = lock.withLock {
            guard !cancelled else { return [] }
            return chunker.flushRemaining()
        }
        let minTailSamples = Int((Self.minTrailingChunkSeconds * Double(Recording.sampleRate)).rounded())
        let hadPriorChunks = lock.withLock { activeChain != nil }
        if !remaining.isEmpty && (!hadPriorChunks || remaining.count >= minTailSamples) {
            enqueueDecode(remaining, emitPartial: false, isTail: true)
        }
        let chain = lock.withLock { activeChain }
        if let chain {
            try await chain.value
        }

        let tailWallMs = (CFAbsoluteTimeGetCurrent() - stopStart) * 1000.0
        let snapshot = lock.withLock {
            (
                parts: committedParts,
                telemetries: telemetries,
                chunks: decodedChunkCount,
                audioSec: Double(totalAppendedSamples) / Double(Recording.sampleRate)
            )
        }
        let joined = AppleSpeechEngine.joinTranscriptParts(snapshot.parts, language: language)
        onComplete?(snapshot.audioSec, tailWallMs, snapshot.chunks, snapshot.telemetries)
        guard !joined.isEmpty else {
            throw SpeechError.noSpeech
        }
        return joined
    }

    public func cancel() async {
        let chain: Task<Void, Error>? = lock.withLock {
            cancelled = true
            _ = chunker.flushRemaining()
            let current = activeChain
            activeChain = nil
            return current
        }
        chain?.cancel()
    }

    private func enqueueDecode(_ rawChunk: [Float], emitPartial: Bool, isTail: Bool) {
        _ = isTail
        lock.withLock {
            guard !cancelled else { return }
            let previous = activeChain
            let cleaner = chunkCleaner
            let decoder = decodeChunk
            let lang = language
            let nextTask = Task<Void, Error>(priority: .userInitiated) { [weak self] in
                if let previous {
                    try await previous.value
                }
                try Task.checkCancellation()
                guard let self else { return }

                // Run the shared Go adaptive audio front-end (95 Hz HPF + SNR-gated GTCRN denoiser +
                // quiet/whisper soft gain + limiter) BEFORE silence trim & ANE decode so streaming
                // preserves 100% of Build 100's KTV/subway/whisper accuracy.
                let preparedSamples: [Float]
                if let cleaner {
                    let (cleaned, rep) = await cleaner(rawChunk)
                    preparedSamples = cleaned.isEmpty ? rawChunk : cleaned
                    if let rep {
                        self.lock.withLock {
                            self.totalDSPProcessMs += rep.processMs ?? 0
                            var merged = rep
                            merged.processMs = self.totalDSPProcessMs
                            self.aggregatedAudioReport = merged
                        }
                    }
                } else {
                    preparedSamples = rawChunk
                }

                let trimmed = AudioTrimmer.trimSilence(Recording(samples: preparedSamples))
                let working = trimmed.samples.isEmpty ? preparedSamples : trimmed.samples
                guard !Qwen3ASRANESpeechEngine.isEffectivelySilent(working) else { return }

                try Task.checkCancellation()
                let (piece, telemetry) = try await decoder(working)
                try Task.checkCancellation()
                let cleanedText = piece.trimmingCharacters(in: .whitespacesAndNewlines)
                let partialToEmit: (String, (@Sendable (String) -> Void)?)? = self.lock.withLock {
                    guard !self.cancelled else { return nil }
                    self.decodedChunkCount += 1
                    if let telemetry {
                        self.telemetries.append(telemetry)
                    }
                    if !cleanedText.isEmpty {
                        self.committedParts.append(cleanedText)
                        if emitPartial {
                            let joined = AppleSpeechEngine.joinTranscriptParts(self.committedParts, language: lang)
                            return (joined, self.onPartial)
                        }
                    }
                    return nil
                }
                if let (text, handler) = partialToEmit, !text.isEmpty {
                    handler?(text)
                }
            }
            activeChain = nextTask
        }
    }
}

/// On-device `Qwen3-ASR-1.7B` SpeechEngine powered by Apple Neural Engine (`CoreAI` + `CoreML`).
/// - Uses pause-triggered incremental streaming (concurrency = 1) while speaking so Stop only waits
///   for the final short tail, with zero extra overhead on short (< 5.5 s) utterances.
/// - Automatically splits long continuous recordings at low-energy pauses so chunks never overflow `CAP = 512`.
/// - Includes a silence energy guard and greedy-decode repetition breaker.
public final class Qwen3ASRANESpeechEngine: StreamingSpeechEngine, @unchecked Sendable {
    public static let maxChunkSeconds: Double = 14.0
    public static let silenceSearchSeconds: Double = 3.0

    /// Shared engine instance used by `VoiceSession` and `Qwen3ASRANEModelManager` so weights,
    /// idle unload timer, and telemetry are shared across Voice, History re-run, and DictationHost.
    public static let shared = Qwen3ASRANESpeechEngine()

    public let store: Qwen3ASRANEModelStore
    private let capabilityProvider: @Sendable () -> Qwen3ASRANEDeviceCapability
    private let memoryPressureSource: DispatchSourceMemoryPressure?
    private let summaryLock = NSLock()
    private var _latestRunSummary: Qwen3ASRANERunSummary?
    private var _chunkCleaner: Qwen3ASRANEStreamingSession.ChunkCleaner?

    public func setChunkCleaner(_ cleaner: Qwen3ASRANEStreamingSession.ChunkCleaner?) {
        summaryLock.withLock { _chunkCleaner = cleaner }
    }

    #if canImport(CoreAI)
    private let runtimeBox: Any?
    #endif

    public init(
        store: Qwen3ASRANEModelStore = .shared,
        idleUnloadSeconds: TimeInterval = Qwen3ASRANEDeviceCapability.recommendedIdleUnloadSeconds(
            physicalMemoryGB: Qwen3ASRANEModelStore.physicalMemoryGB()
        ),
        capabilityProvider: @escaping @Sendable () -> Qwen3ASRANEDeviceCapability = { Qwen3ASRANEModelStore.deviceCapability() }
    ) {
        self.store = store
        self.capabilityProvider = capabilityProvider
        #if canImport(CoreAI)
        if #available(iOS 27.0, macOS 27.0, *) {
            self.runtimeBox = Qwen3ASRANERuntime(idleUnloadSeconds: idleUnloadSeconds)
        } else {
            self.runtimeBox = nil
        }
        #endif
        let source = DispatchSource.makeMemoryPressureSource(
            eventMask: [.warning, .critical],
            queue: .global(qos: .utility)
        )
        self.memoryPressureSource = source
        source.setEventHandler { [weak self] in
            if LocalEngines.keepsBoth { return }
            if LocalEngines.dictating != nil { return } // AppModel handles memory warning safely when not dictating.
            Task { [weak self] in
                await self?.unloadMemory()
            }
        }
        source.resume()
    }

    deinit {
        memoryPressureSource?.cancel()
    }

    /// Splits recordings longer than `maxChunkSeconds` (14 s) at low-energy pauses so each chunk
    /// fits comfortably inside Qwen3-ASR ANE's `CAP = 512` host-KV window alongside prompt hints.
    public static func splitChunks(
        _ recording: Recording,
        maxSeconds: Double = maxChunkSeconds,
        searchSeconds: Double = silenceSearchSeconds
    ) -> [Recording] {
        AppleSpeechEngine.splitChunks(recording, maxSeconds: maxSeconds, searchSeconds: searchSeconds)
    }

    /// Returns true if the audio is effectively silence / ultra-low noise floor so we skip ANE
    /// instead of risking Qwen3-ASR dictionary-echo hallucinations.
    public static func isEffectivelySilent(_ samples: [Float]) -> Bool {
        guard !samples.isEmpty else { return true }
        var peak: Float = 0
        var sumSq: Double = 0
        for s in samples {
            let a = abs(s)
            if a > peak { peak = a }
            sumSq += Double(s) * Double(s)
        }
        let rms = sqrt(sumSq / Double(samples.count))
        return peak < 0.002 && rms < 0.0005
    }

    public func startStreaming(
        language: String?,
        languageHints: [String]?,
        terms: [Term],
        prompt: String?
    ) async throws -> (any StreamingSpeechSession)? {
        // Trigger background warm reload while the user speaks so Stop -> Final hits warm cache.
        prewarmInBackground()
        guard capabilityProvider().isAllowed, store.isDownloaded else {
            return nil
        }
        #if canImport(CoreAI)
        guard #available(iOS 27.0, macOS 27.0, *),
              let runtime = runtimeBox as? Qwen3ASRANERuntime else {
            return nil
        }
        let systemPrompt = Self.buildSystemPrompt(context: prompt, terms: terms)
        let storeRef = store
        let memBeforeMB = Qwen3ASRANEMemory.residentFootprintMB()
        let thermalBefore = Qwen3ASRANEMemory.thermalStateLabel()
        let batteryBefore = await Self.sampleBatteryState()
        let cleaner = summaryLock.withLock { _chunkCleaner }
        return Qwen3ASRANEStreamingSession(
            language: language,
            chunkCleaner: cleaner,
            decodeChunk: { chunk in
                try await runtime.transcribeChunk(
                    samples: chunk[...],
                    language: language,
                    systemPrompt: systemPrompt,
                    store: storeRef
                )
            },
            onComplete: { [weak self] audioSeconds, tailWallMs, chunks, telemetries in
                storeRef.markCompiled()
                let totalLoadMs = telemetries.reduce(0.0) { $0 + $1.loadMs }
                let anyColdLoad = telemetries.contains(where: \.wasColdLoad)
                let totalEncMs = telemetries.reduce(0.0) { $0 + $1.encoderMs }
                let totalPrefillMs = telemetries.reduce(0.0) { $0 + $1.prefillMs }
                let firstTTFTMs = telemetries.first?.ttftMs ?? 0
                let totalDecodeMs = telemetries.reduce(0.0) { $0 + $1.decodeMs }
                let totalTokens = telemetries.reduce(0) { $0 + $1.decodeTokens }
                let computeWallMs = telemetries.reduce(0.0) { $0 + $1.totalMs }
                let peakResidentMB = telemetries.map(\.residentMB).max() ?? memBeforeMB
                let minAvailMemMB = telemetries.compactMap(\.availableMemMB).min()
                let thermalAfter = Qwen3ASRANEMemory.thermalStateLabel()
                let tokPerSec: Double? = (totalDecodeMs > 0 && totalTokens > 0)
                    ? Double(totalTokens) / (totalDecodeMs / 1000.0)
                    : nil
                let rtf: Double? = audioSeconds > 0 ? (computeWallMs / 1000.0) / audioSeconds : nil
                self?.recordRunSummary(Qwen3ASRANERunSummary(
                    path: "stream",
                    chunks: chunks,
                    tokPerSec: tokPerSec,
                    rtf: rtf,
                    ttftMs: firstTTFTMs > 0 ? Int(firstTTFTMs.rounded()) : nil,
                    loadMs: totalLoadMs > 0 ? Int(totalLoadMs.rounded()) : nil,
                    wasColdLoad: anyColdLoad,
                    encodeMs: totalEncMs > 0 ? Int(totalEncMs.rounded()) : nil,
                    prefillMs: totalPrefillMs > 0 ? Int(totalPrefillMs.rounded()) : nil,
                    decodeMs: totalDecodeMs > 0 ? Int(totalDecodeMs.rounded()) : nil
                ))
                Task { @MainActor in
                    let batteryAfter = Self.sampleBatteryState()
                    var fields = Self.telemetryDiagnosticFields(
                        audioSeconds: audioSeconds,
                        chunks: chunks,
                        loadMs: totalLoadMs,
                        wasColdLoad: anyColdLoad,
                        encoderMs: totalEncMs,
                        prefillMs: totalPrefillMs,
                        ttftMs: firstTTFTMs,
                        decodeMs: totalDecodeMs,
                        decodeTokens: totalTokens,
                        totalWallMs: computeWallMs,
                        memBeforeMB: memBeforeMB,
                        memPeakMB: peakResidentMB,
                        availMemMinMB: minAvailMemMB,
                        thermalBefore: thermalBefore,
                        thermalAfter: thermalAfter,
                        batteryBeforePct: batteryBefore.percent,
                        batteryAfterPct: batteryAfter.percent,
                        batteryState: batteryAfter.state,
                        lowPowerMode: Qwen3ASRANEMemory.isLowPowerModeEnabled()
                    )
                    fields["path"] = "stream"
                    fields["tailMs"] = String(format: "%.0f", tailWallMs)
                    DiagnosticsLog.shared.record(
                        .asr,
                        "asr.ane",
                        durationMs: Int(tailWallMs.rounded()),
                        fields: fields
                    )
                }
            }
        )
        #else
        return nil
        #endif
    }

    public func startStreaming(language: String?, terms: [Term]) async throws -> (any StreamingSpeechSession)? {
        try await startStreaming(language: language, languageHints: nil, terms: terms, prompt: nil)
    }

    private func requireSupportedDevice() throws {
        switch capabilityProvider() {
        case .supported, .borderlineMemory:
            return
        case .unsupportedOS:
            throw SpeechError.unavailable("Qwen3-ASR 1.7B (ANE) requires iOS 27 / macOS 27 with Apple Core AI.")
        case .unsupportedMemory(let ramGB):
            throw SpeechError.unavailable(
                String(format: "Qwen3-ASR 1.7B (ANE) requires at least 6 GB RAM (this device has %.1f GB).", ramGB)
            )
        }
    }

    public func transcribe(_ input: SpeechInput) async throws -> String {
        if Self.isEffectivelySilent(input.recording.samples) {
            throw SpeechError.noSpeech
        }
        try requireSupportedDevice()
        guard store.isDownloaded else {
            throw SpeechError.unavailable("Qwen3-ASR 1.7B (ANE) is not downloaded yet. Open Settings → Providers → On-device to download it.")
        }

        #if canImport(CoreAI)
        guard #available(iOS 27.0, macOS 27.0, *),
              let runtime = runtimeBox as? Qwen3ASRANERuntime else {
            throw SpeechError.unavailable("Qwen3-ASR ANE requires iOS 27 / macOS 27 with Apple Core AI.")
        }

        let trimmed = AudioTrimmer.trimSilence(input.recording)
        let working = trimmed.samples.isEmpty ? input.recording : trimmed
        if Self.isEffectivelySilent(working.samples) {
            throw SpeechError.noSpeech
        }

        let systemPrompt = Self.buildSystemPrompt(context: input.prompt, terms: input.terms)
        let chunks = Self.splitChunks(working)
        var parts: [String] = []
        parts.reserveCapacity(chunks.count)

        let wallStart = CFAbsoluteTimeGetCurrent()
        let memBeforeMB = Qwen3ASRANEMemory.residentFootprintMB()
        let thermalBefore = Qwen3ASRANEMemory.thermalStateLabel()
        let batteryBefore = await Self.sampleBatteryState()

        var totalLoadMs = 0.0
        var anyColdLoad = false
        var totalEncMs = 0.0
        var totalPrefillMs = 0.0
        var firstTTFTMs = 0.0
        var totalDecodeMs = 0.0
        var totalTokens = 0
        var peakResidentMB = memBeforeMB
        var minAvailMemMB: Double? = Qwen3ASRANEMemory.availableMemoryMB()
        var ranChunks = 0

        do {
            for chunk in chunks {
                try Task.checkCancellation()
                if Self.isEffectivelySilent(chunk.samples) { continue }
                let (piece, telemetry) = try await runtime.transcribeChunk(
                    samples: chunk.samples[...],
                    language: input.language,
                    systemPrompt: systemPrompt,
                    store: store
                )
                ranChunks += 1
                totalLoadMs += telemetry.loadMs
                if telemetry.wasColdLoad { anyColdLoad = true }
                totalEncMs += telemetry.encoderMs
                totalPrefillMs += telemetry.prefillMs
                if ranChunks == 1 { firstTTFTMs = telemetry.ttftMs }
                totalDecodeMs += telemetry.decodeMs
                totalTokens += telemetry.decodeTokens
                peakResidentMB = max(peakResidentMB, telemetry.residentMB)
                if let avail = telemetry.availableMemMB {
                    minAvailMemMB = minAvailMemMB.map { min($0, avail) } ?? avail
                }
                let cleaned = piece.trimmingCharacters(in: .whitespacesAndNewlines)
                if !cleaned.isEmpty {
                    parts.append(cleaned)
                }
            }
        } catch {
            let elapsedMs = Int(((CFAbsoluteTimeGetCurrent() - wallStart) * 1000.0).rounded())
            let memAfterMB = Qwen3ASRANEMemory.residentFootprintMB()
            let availAfter = Qwen3ASRANEMemory.availableMemoryMB()
            let batteryAfter = await Self.sampleBatteryState()
            var errFields: [String: String] = [
                "error": error.localizedDescription,
                "audioMs": "\(Int((Double(working.samples.count) / Double(Qwen3ASRMelSpectrogram.sampleRate) * 1000.0).rounded()))",
                "chunksDone": "\(ranChunks)/\(chunks.count)",
                "memBeforeMB": String(format: "%.0f", memBeforeMB),
                "memAfterMB": String(format: "%.0f", memAfterMB),
                "thermal": Qwen3ASRANEMemory.thermalStateLabel(),
                "batteryState": batteryAfter.state,
                "lowPower": Qwen3ASRANEMemory.isLowPowerModeEnabled() ? "true" : "false",
            ]
            if let pct = batteryAfter.percent { errFields["batteryPct"] = "\(pct)%" }
            if let avail = availAfter { errFields["availMemMB"] = String(format: "%.0f", avail) }
            DiagnosticsLog.shared.record(.asr, "asr.ane.error", durationMs: elapsedMs, fields: errFields)
            throw error
        }

        let totalWallMs = (CFAbsoluteTimeGetCurrent() - wallStart) * 1000.0
        let audioSeconds = Double(working.samples.count) / Double(Qwen3ASRMelSpectrogram.sampleRate)
        let thermalAfter = Qwen3ASRANEMemory.thermalStateLabel()
        let batteryAfter = await Self.sampleBatteryState()
        let fields = Self.telemetryDiagnosticFields(
            audioSeconds: audioSeconds,
            chunks: ranChunks,
            loadMs: totalLoadMs,
            wasColdLoad: anyColdLoad,
            encoderMs: totalEncMs,
            prefillMs: totalPrefillMs,
            ttftMs: firstTTFTMs,
            decodeMs: totalDecodeMs,
            decodeTokens: totalTokens,
            totalWallMs: totalWallMs,
            memBeforeMB: memBeforeMB,
            memPeakMB: peakResidentMB,
            availMemMinMB: minAvailMemMB,
            thermalBefore: thermalBefore,
            thermalAfter: thermalAfter,
            batteryBeforePct: batteryBefore.percent,
            batteryAfterPct: batteryAfter.percent,
            batteryState: batteryAfter.state,
            lowPowerMode: Qwen3ASRANEMemory.isLowPowerModeEnabled()
        )
        DiagnosticsLog.shared.record(
            .asr,
            "asr.ane",
            durationMs: Int(totalWallMs.rounded()),
            fields: fields
        )

        let joined = AppleSpeechEngine.joinTranscriptParts(parts, language: input.language)
        let batchTokPerSec: Double? = (totalDecodeMs > 0 && totalTokens > 0)
            ? Double(totalTokens) / (totalDecodeMs / 1000.0)
            : nil
        let batchRTF: Double? = audioSeconds > 0 ? (totalWallMs / 1000.0) / audioSeconds : nil
        recordRunSummary(Qwen3ASRANERunSummary(
            path: "batch",
            chunks: ranChunks,
            tokPerSec: batchTokPerSec,
            rtf: batchRTF,
            ttftMs: firstTTFTMs > 0 ? Int(firstTTFTMs.rounded()) : nil,
            loadMs: totalLoadMs > 0 ? Int(totalLoadMs.rounded()) : nil,
            wasColdLoad: anyColdLoad,
            encodeMs: totalEncMs > 0 ? Int(totalEncMs.rounded()) : nil,
            prefillMs: totalPrefillMs > 0 ? Int(totalPrefillMs.rounded()) : nil,
            decodeMs: totalDecodeMs > 0 ? Int(totalDecodeMs.rounded()) : nil
        ))
        store.markCompiled()
        guard !joined.isEmpty else {
            throw SpeechError.noSpeech
        }
        return joined
        #else
        throw SpeechError.unavailable("This build does not include Apple Core AI.")
        #endif
    }

    /// Formats optional `SpeechContext` + up to 24 dictionary terms into a compact system hint
    /// suitable for Qwen3-ASR's KV 512 budget.
    public static func buildSystemPrompt(context: String?, terms: [Term]) -> String? {
        var segments: [String] = []
        if let ctx = context?.trimmingCharacters(in: .whitespacesAndNewlines), !ctx.isEmpty {
            segments.append(String(ctx.prefix(240)))
        }
        let activeTerms = terms
            .map { $0.term.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        if !activeTerms.isEmpty {
            let capped = Array(activeTerms.prefix(24))
            segments.append("Terms: " + capped.joined(separator: ", "))
        }
        guard !segments.isEmpty else { return nil }
        return segments.joined(separator: "\n")
    }

    /// With the dictionary in its prompt the 1.7B can rarely stall after 0–2 tokens on >2 s audio.
    /// Avoid doubling latency on normal slow speech with pauses.
    static func isSuspiciouslyShort(tokens: Int, seconds: Double, prompt: String?) -> Bool {
        prompt != nil && seconds > 2.0 && tokens <= 2
    }

    public func canPrewarmCompiledModel() -> Bool {
        capabilityProvider().isAllowed && store.isCompiled
    }

    public func prewarmInBackground(priority: TaskPriority = .userInitiated) {
        guard capabilityProvider().isAllowed, store.isDownloaded else { return }
        #if canImport(CoreAI)
        guard #available(iOS 27.0, macOS 27.0, *),
              let runtime = runtimeBox as? Qwen3ASRANERuntime else { return }
        let s = store
        Task.detached(priority: priority) {
            try? await runtime.warmLoad(store: s)
        }
        #endif
    }

    /// Loads the model into memory, or says why it cannot (LocalEngines' loader; `prewarmInBackground` drops the error).
    public func load() async throws {
        try requireSupportedDevice()
        guard store.isDownloaded else { throw LocalEngineError.unavailable("Qwen3-ASR 1.7B missing") }
        #if canImport(CoreAI)
        guard #available(iOS 27.0, macOS 27.0, *), let runtime = runtimeBox as? Qwen3ASRANERuntime else { return }
        try await runtime.warmLoad(store: store)
        store.markCompiled()
        #endif
    }

    public func prepareAndCompile() async throws -> Double {
        try requireSupportedDevice()
        #if canImport(CoreAI)
        guard #available(iOS 27.0, macOS 27.0, *),
              let runtime = runtimeBox as? Qwen3ASRANERuntime else {
            throw SpeechError.unavailable("Qwen3-ASR ANE requires iOS 27 / macOS 27.")
        }
        let batBefore = await Self.sampleBatteryState()
        let energyBefore = TelemetryAnalytics.currentEnergyMJ()
        let startWall = CFAbsoluteTimeGetCurrent()
        do {
            let elapsed = try await runtime.prepareAndCompile(store: store)
            store.markCompiled()
            let battery = await Self.sampleBatteryState()
            let footprintMB = Qwen3ASRANEMemory.residentFootprintMB()
            let thermal = Qwen3ASRANEMemory.thermalStateLabel()
            var fields: [String: String] = [
                "memPeakMB": String(format: "%.0f", footprintMB),
                "thermal": thermal,
                "batteryState": battery.state,
                "lowPower": Qwen3ASRANEMemory.isLowPowerModeEnabled() ? "true" : "false",
            ]
            if let avail = Qwen3ASRANEMemory.availableMemoryMB() {
                fields["availMemMB"] = String(format: "%.0f", avail)
            }
            if let pct = battery.percent {
                fields["batteryPct"] = "\(pct)%"
            }
            DiagnosticsLog.shared.record(.asr, "asr.ane.compile", durationMs: Int((elapsed * 1000.0).rounded()), fields: fields)
            let charging = battery.state == "charging" || battery.state == "full" || batBefore.state == "charging" || batBefore.state == "full"
            let batDelta: Double? = {
                guard !charging, let b = batBefore.percent, let a = battery.percent else { return nil }
                return Double(max(0, b - a))
            }()
            let energyDelta = TelemetryAnalytics.energyDeltaMJ(start: energyBefore, end: TelemetryAnalytics.currentEnergyMJ())
            DiagnosticsLog.shared.recordTelemetryRun(DiagnosticsStore.TelemetryRun(
                source: "app",
                stage: "ane_compile",
                speechProvider: "Qwen3-ASR 1.7B (ANE)",
                totalMs: Int((elapsed * 1000.0).rounded()),
                success: true,
                batteryBeforePct: batBefore.percent,
                batteryAfterPct: battery.percent,
                batteryDeltaPct: batDelta,
                batteryCharging: charging,
                residentMB: footprintMB,
                peakResidentMB: footprintMB,
                thermalState: thermal,
                energyMJ: energyDelta
            ))
            return elapsed
        } catch {
            let elapsedMs = Int(((CFAbsoluteTimeGetCurrent() - startWall) * 1000.0).rounded())
            let battery = await Self.sampleBatteryState()
            let footprintMB = Qwen3ASRANEMemory.residentFootprintMB()
            let charging = battery.state == "charging" || battery.state == "full" || batBefore.state == "charging" || batBefore.state == "full"
            let energyDelta = TelemetryAnalytics.energyDeltaMJ(start: energyBefore, end: TelemetryAnalytics.currentEnergyMJ())
            DiagnosticsLog.shared.recordTelemetryRun(DiagnosticsStore.TelemetryRun(
                source: "app",
                stage: "ane_compile",
                speechProvider: "Qwen3-ASR 1.7B (ANE)",
                totalMs: elapsedMs,
                success: false,
                errorCategory: "ane_compile",
                batteryBeforePct: batBefore.percent,
                batteryAfterPct: battery.percent,
                batteryCharging: charging,
                residentMB: footprintMB,
                peakResidentMB: footprintMB,
                thermalState: Qwen3ASRANEMemory.thermalStateLabel(),
                energyMJ: energyDelta
            ))
            throw error
        }
        #else
        throw SpeechError.unavailable("This build does not include Apple Core AI.")
        #endif
    }

    /// Formats structured ANE latency, memory, thermal, and battery fields for `DiagnosticsLog`.
    public static func telemetryDiagnosticFields(
        audioSeconds: Double,
        chunks: Int,
        loadMs: Double,
        wasColdLoad: Bool,
        encoderMs: Double,
        prefillMs: Double,
        ttftMs: Double,
        decodeMs: Double,
        decodeTokens: Int,
        totalWallMs: Double,
        memBeforeMB: Double,
        memPeakMB: Double,
        availMemMinMB: Double?,
        thermalBefore: String,
        thermalAfter: String,
        batteryBeforePct: Int?,
        batteryAfterPct: Int?,
        batteryState: String,
        lowPowerMode: Bool
    ) -> [String: String] {
        let audioMs = max(1, Int((audioSeconds * 1000.0).rounded()))
        let tokPerSec = (decodeMs > 0 && decodeTokens > 0)
            ? Double(decodeTokens) / (decodeMs / 1000.0)
            : 0.0
        let rtf = audioSeconds > 0 ? (totalWallMs / 1000.0) / audioSeconds : 0.0
        var fields: [String: String] = [
            "audioMs": "\(audioMs)",
            "chunks": "\(chunks)",
            "coldLoad": wasColdLoad ? "true" : "false",
            "loadMs": String(format: "%.0f", loadMs),
            "encMs": String(format: "%.0f", encoderMs),
            "prefillMs": String(format: "%.0f", prefillMs),
            "ttftMs": String(format: "%.0f", ttftMs),
            "decodeMs": String(format: "%.0f", decodeMs),
            "tokCount": "\(decodeTokens)",
            "tokPerSec": String(format: "%.1f", tokPerSec),
            "rtf": String(format: "%.3f", rtf),
            "memBeforeMB": String(format: "%.0f", memBeforeMB),
            "memPeakMB": String(format: "%.0f", memPeakMB),
            "thermalBefore": thermalBefore,
            "thermalAfter": thermalAfter,
            "batteryState": batteryState,
            "lowPower": lowPowerMode ? "true" : "false",
        ]
        if let avail = availMemMinMB {
            fields["availMemMinMB"] = String(format: "%.0f", avail)
        }
        if let bBefore = batteryBeforePct, let bAfter = batteryAfterPct {
            fields["batteryPct"] = bBefore == bAfter ? "\(bAfter)%" : "\(bBefore)%->\(bAfter)%"
        } else if let bAfter = batteryAfterPct {
            fields["batteryPct"] = "\(bAfter)%"
        }
        return fields
    }

    @MainActor
    static func sampleBatteryState() -> (percent: Int?, state: String) {
        #if os(iOS)
        let device = UIDevice.current
        let wasMonitoringEnabled = device.isBatteryMonitoringEnabled
        if !wasMonitoringEnabled {
            device.isBatteryMonitoringEnabled = true
        }
        defer {
            if !wasMonitoringEnabled {
                device.isBatteryMonitoringEnabled = false
            }
        }
        let level = device.batteryLevel
        let pct = level >= 0 ? Int((level * 100.0).rounded()) : nil
        let stateLabel: String
        switch device.batteryState {
        case .unplugged: stateLabel = "unplugged"
        case .charging: stateLabel = "charging"
        case .full: stateLabel = "full"
        case .unknown: stateLabel = "unknown"
        @unknown default: stateLabel = "unknown"
        }
        return (pct, stateLabel)
        #else
        return (nil, "macos")
        #endif
    }

    public func unloadMemory() async {
        #if canImport(CoreAI)
        guard #available(iOS 27.0, macOS 27.0, *),
              let runtime = runtimeBox as? Qwen3ASRANERuntime else { return }
        await runtime.unload()
        #endif
    }

    public func isLoadedInMemory() async -> Bool {
        #if canImport(CoreAI)
        guard #available(iOS 27.0, macOS 27.0, *),
              let runtime = runtimeBox as? Qwen3ASRANERuntime else { return false }
        return await runtime.isLoaded
        #else
        return false
        #endif
    }

    public func latestRunSummary() -> Qwen3ASRANERunSummary? {
        summaryLock.withLock { _latestRunSummary }
    }

    private func recordRunSummary(_ summary: Qwen3ASRANERunSummary) {
        summaryLock.withLock { _latestRunSummary = summary }
    }

    public func latestTelemetry() async -> Qwen3ASRANETelemetry? {
        #if canImport(CoreAI)
        guard #available(iOS 27.0, macOS 27.0, *),
              let runtime = runtimeBox as? Qwen3ASRANERuntime else { return nil }
        return await runtime.lastTelemetry
        #else
        return nil
        #endif
    }
}

/// Observable `@MainActor` controller for downloading, precompiling, testing, and monitoring
/// the experimental Qwen3-ASR 1.7B ANE model from Settings.
@MainActor
public final class Qwen3ASRANEModelManager: ObservableObject {
    public enum Phase: Equatable {
        case notDownloaded
        case downloading(DownloadState)
        case downloadFailed(DownloadFailure)
        case downloaded
        case compiling(elapsedSeconds: Int)
        case ready(compileSeconds: Double?)
        case failed(String)
    }

    private static let mirrorDefaultsKey = "voxt.local.downloadMirror"
    @Published public internal(set) var phase: Phase = .notDownloaded
    @Published public var mirror: Qwen3ASRANEMirror = .huggingFace {
        didSet {
            UserDefaults.standard.set(mirror.rawValue, forKey: Self.mirrorDefaultsKey)
            downloader?.selectSource(index: mirror == .huggingFace ? 0 : 1)
        }
    }
    @Published public private(set) var lastTelemetry: Qwen3ASRANETelemetry?
    @Published public private(set) var isLoadedInMemory: Bool = false
    @Published public private(set) var selfTestMessage: String?
    public private(set) var unloadRequestCount: Int = 0
    public private(set) var prewarmRequestCount: Int = 0

    public let engine: Qwen3ASRANESpeechEngine
    public var store: Qwen3ASRANEModelStore { engine.store }
    /// Set by the app: a dictation runs or another model loads, so a compile nobody tapped for waits.
    public var busy: () -> Bool = { false }

    private let makeDownloader: (Qwen3ASRANEModelStore) -> ModelDownloader
    /// Made at the first download, or at launch to go on with one.
    public private(set) var downloader: ModelDownloader?
    private var downloads: AnyCancellable?
    private var inForeground: Bool?
    private var activeTask: Task<Void, Never>?
    private var compileTimerTask: Task<Void, Never>?

    public init(engine: Qwen3ASRANESpeechEngine = .shared,
                downloader: @escaping (Qwen3ASRANEModelStore) -> ModelDownloader = Qwen3ASRANEModelStore.downloader) {
        self.engine = engine
        makeDownloader = downloader
        if let raw = UserDefaults.standard.string(forKey: Self.mirrorDefaultsKey),
           let saved = Qwen3ASRANEMirror(rawValue: raw) {
            self.mirror = saved
        }
        refreshStatus()
        if !store.isDownloaded, FileManager.default.fileExists(atPath: store.stagingDirectory.path) { follow().start() }
    }

    /// The app came to the front or is leaving it (ModelDownloader.setForeground).
    public func setForeground(_ active: Bool) {
        inForeground = active
        downloader?.setForeground(active)
    }

    private func follow() -> ModelDownloader {
        if let downloader { return downloader }
        let made = makeDownloader(store)
        made.selectSource(index: mirror == .huggingFace ? 0 : 1)
        made.setForeground(inForeground == true)
        downloader = made
        downloads = made.$state.sink { state in MainActor.assumeIsolated { [weak self] in self?.show(state, from: made.readyFolder) } }
        return made
    }

    private func show(_ state: DownloadState, from ready: URL) {
        switch state.phase {
        case .downloading, .waitingForWiFi, .waitingForNetwork, .verifying:
            phase = .downloading(state)
        case .failed(let failure):
            phase = .downloadFailed(failure)
        case .paused:
            if case .downloading = phase { phase = .notDownloaded }
            refreshStatus()
        case .ready where !store.isDownloaded:
            do {
                try store.install(from: ready)
                phase = .downloaded
                compileWhenIdle()
            } catch { phase = .downloadFailed(.storage(error.localizedDescription)) }
        case .ready, .idle:
            break
        }
    }

    public func refreshStatus() {
        switch phase {
        case .downloading, .compiling:
            break
        default:
            if store.isCompiled {
                if case .ready = phase {
                    // Keep any compileSeconds captured during this session.
                } else {
                    phase = .ready(compileSeconds: nil)
                }
            } else if store.isDownloaded {
                phase = .downloaded
            } else {
                phase = .notDownloaded
            }
        }
        Task {
            isLoadedInMemory = await engine.isLoadedInMemory()
            lastTelemetry = await engine.latestTelemetry()
            if isLoadedInMemory, case .downloaded = phase {
                store.markCompiled()
                phase = .ready(compileSeconds: nil)
            }
        }
    }

    public func startDownload() {
        activeTask?.cancel()
        guard !store.isDownloaded else {
            phase = .downloaded
            return compileWhenIdle()
        }
        try? store.deleteModel()  // files an older version left half done
        follow().restart(from: mirror == .huggingFace ? 0 : 1)
    }

    public func cancelActiveOperation() {
        activeTask?.cancel()
        activeTask = nil
        compileTimerTask?.cancel()
        compileTimerTask = nil
        if case .downloading = phase { downloader?.pause() }  // what is there is kept for the next try
        if case .compiling = phase { phase = store.isCompiled ? .ready(compileSeconds: nil) : .downloaded }
        refreshStatus()
    }

    public func precompile() {
        guard store.isDownloaded else { return }
        activeTask?.cancel()
        compileTimerTask?.cancel()
        phase = .compiling(elapsedSeconds: 0)
        selfTestMessage = nil

        let started = Date()
        compileTimerTask = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: .seconds(1))
                guard !Task.isCancelled else { break }
                let secs = max(1, Int(Date().timeIntervalSince(started)))
                if case .compiling = self?.phase {
                    self?.phase = .compiling(elapsedSeconds: secs)
                }
            }
        }

        activeTask = Task { [weak self] in
            guard let self else { return }
            defer {
                self.compileTimerTask?.cancel()
                self.compileTimerTask = nil
            }
            do {
                let elapsed = try await self.engine.prepareAndCompile()
                guard !Task.isCancelled else { return }
                self.isLoadedInMemory = await self.engine.isLoadedInMemory()
                self.lastTelemetry = await self.engine.latestTelemetry()
                self.phase = .ready(compileSeconds: elapsed)
            } catch is CancellationError {
                self.refreshStatus()
            } catch {
                self.phase = .failed(error.localizedDescription)
            }
        }
    }

    /// Compiles a downloaded model only while genuinely in the foreground (`inForeground == true`).
    private func compileWhenIdle() {
        guard inForeground == true else { return }
        activeTask?.cancel()
        activeTask = Task { [weak self] in
            while self?.busy() == true, self?.inForeground == true, !Task.isCancelled {
                try? await Task.sleep(for: .milliseconds(500))
            }
            guard !Task.isCancelled, let self, self.inForeground == true, self.phase == .downloaded else { return }
            self.precompile()
        }
    }

    /// Warm-loads an already compiled ANE model in the foreground (typically ~0.36 s) so the
    /// first dictation from the keyboard or main app never stalls cold-loading in the background.
    public func prewarmIfCompiled() {
        guard engine.canPrewarmCompiledModel() else {
            refreshStatus()
            if inForeground == true, phase == .downloaded { compileWhenIdle() }
            return
        }
        prewarmRequestCount += 1
        engine.prewarmInBackground(priority: .userInitiated)
    }

    public func unloadWeightsNow() {
        unloadRequestCount += 1
        Task {
            await engine.unloadMemory()
            isLoadedInMemory = await engine.isLoadedInMemory()
        }
    }

    public func deleteDownloadedModel() {
        cancelActiveOperation()
        Task {
            await engine.unloadMemory()
            try? store.deleteModel()
            isLoadedInMemory = false
            lastTelemetry = nil
            selfTestMessage = nil
            phase = .notDownloaded
        }
    }
}
