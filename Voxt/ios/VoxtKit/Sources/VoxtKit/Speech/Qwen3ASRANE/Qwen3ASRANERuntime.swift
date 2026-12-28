import Accelerate
import CoreML
import Darwin
import Foundation
import IOSurface
#if os(iOS)
import os
#endif
#if canImport(CoreAI)
import CoreAI
#endif

/// Actor-safe single-flight cache so concurrent ANE cold loads (`warmLoad`, `transcribeChunk`,
/// `prepareAndCompile`) share one in-flight load instead of competing over 2 GB of Core AI
/// weights and IOSurface allocations simultaneously.
public actor Qwen3ASRANESingleFlight<Value: Sendable> {
    private var cached: Value?
    private var inFlight: Task<Value, Error>?

    public init() {}

    public var isLoaded: Bool {
        cached != nil
    }

    public func load(_ operation: @escaping @Sendable () async throws -> Value) async throws -> Value {
        if let cached {
            return cached
        }
        if let existing = inFlight {
            return try await existing.value
        }
        let task = Task<Value, Error> {
            try await operation()
        }
        inFlight = task
        do {
            let value = try await task.value
            // Only cache if this task is still the active in-flight load (not invalidated by reset()).
            if inFlight == task {
                cached = value
                inFlight = nil
            }
            return value
        } catch {
            if inFlight == task {
                inFlight = nil
            }
            throw error
        }
    }

    public func reset() {
        inFlight?.cancel()
        inFlight = nil
        cached = nil
    }
}

/// Runs one operation at a time, in the order they came. An actor alone does not: it takes the next call at every `await`.
actor Qwen3ASRANETurns {
    private var last: Task<Void, Never>?

    func run<Value: Sendable>(_ operation: @escaping @Sendable () async throws -> Value) async throws -> Value {
        let before = last
        let task = Task {
            await before?.value
            try Task.checkCancellation()
            return try await operation()
        }
        last = Task { _ = await task.result }
        return try await withTaskCancellationHandler { try await task.value } onCancel: { task.cancel() }
    }
}

/// Detects runaway autoregressive greedy-decode n-gram loops (e.g. `"那，是同一些人，"` repeated
/// 20+ times on a language/prompt mismatch) so ANE decoding breaks immediately instead of burning
/// the remaining KV budget and polluting downstream LLM cleanup.
public enum Qwen3ASRANERepetitionGuard {
    /// The prefix to keep, one copy of the phrase, when the decode runs away: `tokens` ends in a loop and is more than
    /// the audio can hold, or reached the decode's limit (`atLimit`). A phrase the speaker did repeat fits its audio
    /// and is kept, with what follows it. 200 real recordings: at most 5.4 tokens per second.
    public static func runawayTrimIndex(_ tokens: [Int], audioSeconds: Double, atLimit: Bool = false) -> Int? {
        guard atLimit || Double(tokens.count) > 16 + 10 * audioSeconds, let trimmed = detectLoopTrimIndex(tokens) else { return nil }
        // the shortest period that explains what was trimmed, then back to where the loop began
        guard let period = (1...12).first(where: { p in (trimmed..<tokens.count).allSatisfy { $0 >= p && tokens[$0] == tokens[$0 - p] } }) else { return trimmed }
        var start = trimmed
        while start > period, tokens[start - 1] == tokens[start - 1 - period] { start -= 1 }
        TakeLog.shared?.event("asr.loop", ["tokens": tokens.count, "kept": start])
        return start
    }

    /// Returns the prefix length to keep (retaining the first occurrence of the repeated phrase)
    /// when `tokens` ends in a consecutive repetition loop, or `nil` when no loop is present.
    public static func detectLoopTrimIndex(
        _ tokens: [Int],
        maxPeriod: Int = 12
    ) -> Int? {
        let count = tokens.count
        guard count >= 6 else { return nil }
        let cappedPeriod = min(maxPeriod, count / 3)
        guard cappedPeriod >= 1 else { return nil }

        for period in 1...cappedPeriod {
            let requiredRepeats: Int
            switch period {
            case 1: requiredRepeats = 6 // avoids false positives on "000", "...", "嗯嗯嗯"
            case 2: requiredRepeats = 4 // avoids false positives on "ha ha ha" / "yes, yes, yes"
            default: requiredRepeats = 3
            }
            let window = period * requiredRepeats
            guard count >= window else { continue }

            let tailStart = count - period
            var matchesAll = true
            for r in 1..<requiredRepeats {
                let cmpStart = count - (r + 1) * period
                for i in 0..<period {
                    if tokens[cmpStart + i] != tokens[tailStart + i] {
                        matchesAll = false
                        break
                    }
                }
                if !matchesAll { break }
            }
            if matchesAll {
                // Keep the first copy of the repeated phrase and drop the (requiredRepeats - 1) duplicates.
                return count - (requiredRepeats - 1) * period
            }
        }
        return nil
    }
}

/// Performance and resource telemetry captured on each on-device ANE transcription run.
public struct Qwen3ASRANETelemetry: Equatable, Sendable {
    public let audioSeconds: Double
    public let loadMs: Double
    public let wasColdLoad: Bool
    public let encoderMs: Double
    public let prefillMs: Double
    public let ttftMs: Double
    public let decodeMs: Double
    public let decodeTokens: Int
    public let totalMs: Double
    public let residentMB: Double
    public let availableMemMB: Double?
    public let thermalState: String
    public let timestamp: Date
    /// The language the model wrote before the text ("Japanese").
    public let language: String?

    public var decodeTokPerSec: Double {
        guard decodeMs > 0, decodeTokens > 0 else { return 0 }
        return Double(decodeTokens) / (decodeMs / 1000.0)
    }

    public init(
        audioSeconds: Double,
        loadMs: Double = 0,
        wasColdLoad: Bool = false,
        encoderMs: Double,
        prefillMs: Double,
        ttftMs: Double,
        decodeMs: Double,
        decodeTokens: Int,
        totalMs: Double,
        residentMB: Double,
        availableMemMB: Double? = nil,
        thermalState: String,
        timestamp: Date = Date(),
        language: String? = nil
    ) {
        self.audioSeconds = audioSeconds
        self.language = language
        self.loadMs = loadMs
        self.wasColdLoad = wasColdLoad
        self.encoderMs = encoderMs
        self.prefillMs = prefillMs
        self.ttftMs = ttftMs
        self.decodeMs = decodeMs
        self.decodeTokens = decodeTokens
        self.totalMs = totalMs
        self.residentMB = residentMB
        self.availableMemMB = availableMemMB
        self.thermalState = thermalState
        self.timestamp = timestamp
    }
}

public enum Qwen3ASRANEMemory {
    /// Current process physical footprint in MB (includes ANE-wired weights on Apple silicon).
    public static func residentFootprintMB() -> Double {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let kr = withUnsafeMutablePointer(to: &info) { ptr in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { intPtr in
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), intPtr, &count)
            }
        }
        guard kr == KERN_SUCCESS else { return 0 }
        return Double(info.phys_footprint) / (1024.0 * 1024.0)
    }

    /// Remaining memory budget before iOS Jetsam terminates this process (`os_proc_available_memory()`).
    public static func availableMemoryMB() -> Double? {
        #if os(iOS)
        let bytes = os_proc_available_memory()
        guard bytes > 0 else { return nil }
        return Double(bytes) / (1024.0 * 1024.0)
        #else
        return nil
        #endif
    }

    public static func isLowPowerModeEnabled() -> Bool {
        ProcessInfo.processInfo.isLowPowerModeEnabled
    }

    public static func thermalStateLabel() -> String {
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: return "nominal"
        case .fair: return "fair"
        case .serious: return "serious"
        case .critical: return "critical"
        @unknown default: return "unknown"
        }
    }
}

/// Vectorized FP16 argmax helper (always compiled so unit tests can verify exact
/// equivalence with scalar argmax regardless of CoreAI SDK availability).
internal enum Qwen3ASRANEArgmax {
    /// Returns the first index achieving the maximum finite/infinite value in `ptr[0..<count]`
    /// using `SIMD8<Float16>` lane-wise reduction (NaN-safe, strict-`>` tie-breaking).
    static func argmaxFP16(_ ptr: UnsafePointer<Float16>, count: Int) -> Int {
        guard count > 0 else { return 0 }
        let raw = UnsafeRawPointer(ptr)
        let vecCount = count & ~7
        let unrollLimit = count & ~31

        var maxVec0 = SIMD8<Float16>(repeating: -.infinity)
        var maxVec1 = SIMD8<Float16>(repeating: -.infinity)
        var maxVec2 = SIMD8<Float16>(repeating: -.infinity)
        var maxVec3 = SIMD8<Float16>(repeating: -.infinity)

        var i = 0
        while i < unrollLimit {
            let byteOff = i &* 2
            let v0 = raw.loadUnaligned(fromByteOffset: byteOff, as: SIMD8<Float16>.self)
            let v1 = raw.loadUnaligned(fromByteOffset: byteOff &+ 16, as: SIMD8<Float16>.self)
            let v2 = raw.loadUnaligned(fromByteOffset: byteOff &+ 32, as: SIMD8<Float16>.self)
            let v3 = raw.loadUnaligned(fromByteOffset: byteOff &+ 48, as: SIMD8<Float16>.self)
            maxVec0.replace(with: v0, where: v0 .> maxVec0)
            maxVec1.replace(with: v1, where: v1 .> maxVec1)
            maxVec2.replace(with: v2, where: v2 .> maxVec2)
            maxVec3.replace(with: v3, where: v3 .> maxVec3)
            i &+= 32
        }
        while i < vecCount {
            let v = raw.loadUnaligned(fromByteOffset: i &* 2, as: SIMD8<Float16>.self)
            maxVec0.replace(with: v, where: v .> maxVec0)
            i &+= 8
        }
        maxVec0.replace(with: maxVec1, where: maxVec1 .> maxVec0)
        maxVec2.replace(with: maxVec3, where: maxVec3 .> maxVec2)
        maxVec0.replace(with: maxVec2, where: maxVec2 .> maxVec0)

        var maxVal: Float16 = -.infinity
        for lane in 0..<8 {
            let v = maxVec0[lane]
            if v > maxVal { maxVal = v }
        }
        while i < count {
            let v = ptr[i]
            if v > maxVal { maxVal = v }
            i &+= 1
        }

        // Locate the first index achieving `maxVal` for exact strict-`>` tie-breaking.
        let target = SIMD8<Float16>(repeating: maxVal)
        i = 0
        while i < vecCount {
            let v = raw.loadUnaligned(fromByteOffset: i &* 2, as: SIMD8<Float16>.self)
            let eq = v .== target
            if any(eq) {
                for lane in 0..<8 where eq[lane] {
                    return i &+ lane
                }
            }
            i &+= 8
        }
        while i < count {
            if ptr[i] == maxVal {
                return i
            }
            i &+= 1
        }
        return 0
    }
}

/// Thread-safe BPE tokenizer cache hoisted outside `LoadedResources` so idle ANE weight
/// unloads do not re-parse 4.5 MB `vocab.json` + `merges.txt` on subsequent warm reloads.
private final class Qwen3ASRBPECache: @unchecked Sendable {
    static let shared = Qwen3ASRBPECache()
    private let lock = NSLock()
    private var entries: [String: Qwen3ASRBPE] = [:]

    func tokenizer(for store: Qwen3ASRANEModelStore) throws -> Qwen3ASRBPE {
        let key = store.rootDirectory.standardizedFileURL.path
        if let cached = lock.withLock({ entries[key] }) {
            return cached
        }
        let loaded = try Qwen3ASRBPE(vocabURL: store.vocabURL, mergesURL: store.mergesURL)
        lock.withLock {
            entries[key] = loaded
        }
        return loaded
    }
}

#if canImport(CoreAI)

/// Clean-room IOSurface-backed tensor buffer for Core AI zero-copy ANE execution.
@available(iOS 27.0, macOS 27.0, *)
private final class ANETensorBuffer {
    let surface: IOSurface
    let scalarType: NDArray.ScalarType
    let shape: [Int]
    let strides: [Int]
    let elementCount: Int

    init(scalarType: NDArray.ScalarType = .float16, shape: [Int], elementBytes: Int = 2) throws {
        var st = [Int](repeating: 1, count: shape.count)
        if shape.count >= 2 {
            for i in stride(from: shape.count - 2, through: 0, by: -1) {
                st[i] = st[i + 1] * shape[i + 1]
            }
        }
        let width = shape.last ?? 1
        let height = max(1, shape.dropLast().reduce(1, *))
        let bytesPerRow = width * elementBytes
        let totalCount = shape.reduce(1, *)
        let allocSize = max(bytesPerRow * height, totalCount * elementBytes, 16)

        let props: [IOSurfacePropertyKey: Any] = [
            .width: width,
            .height: height,
            .bytesPerElement: elementBytes,
            .bytesPerRow: bytesPerRow,
            .allocSize: allocSize,
            .pixelFormat: 0,
        ]
        guard let surf = IOSurface(properties: props) else {
            throw SpeechError.unavailable("Failed to allocate IOSurface for shape \(shape).")
        }
        surf.lock(options: [], seed: nil)
        memset(surf.baseAddress, 0, surf.allocationSize)
        surf.unlock(options: [], seed: nil)

        self.surface = surf
        self.scalarType = scalarType
        self.shape = shape
        self.strides = st
        self.elementCount = totalCount
    }

    func withFloat16Pointer<R>(_ body: (UnsafeMutablePointer<Float16>) -> R) -> R {
        surface.lock(options: [], seed: nil)
        defer { surface.unlock(options: [], seed: nil) }
        let ptr = surface.baseAddress.assumingMemoryBound(to: Float16.self)
        return body(ptr)
    }

    func withReadOnlyFloat16Pointer<R>(_ body: (UnsafePointer<Float16>) -> R) -> R {
        surface.lock(options: .readOnly, seed: nil)
        defer { surface.unlock(options: .readOnly, seed: nil) }
        let ptr = surface.baseAddress.assumingMemoryBound(to: Float16.self)
        return body(ptr)
    }

    func zeroFill() {
        surface.lock(options: [], seed: nil)
        memset(surface.baseAddress, 0, surface.allocationSize)
        surface.unlock(options: [], seed: nil)
    }
}

/// Memory-mapped read-only FP16 token embedding table (`151936 × 2048` = 593.5 MB) with ~0 resident RAM.
private final class MMapEmbeddingTable {
    static let vocabSize = 151_936
    static let hiddenDim = 2_048

    private let fd: Int32
    private let mappedPtr: UnsafeMutableRawPointer
    private let mappedLength: Int

    init(url: URL) throws {
        let fd = open(url.path, O_RDONLY)
        guard fd >= 0 else {
            throw SpeechError.unavailable("Cannot open embedding table at \(url.lastPathComponent).")
        }
        var st = stat()
        guard fstat(fd, &st) == 0 else {
            close(fd)
            throw SpeechError.unavailable("Cannot stat embedding table.")
        }
        let len = Int(st.st_size)
        let expected = Self.vocabSize * Self.hiddenDim * MemoryLayout<UInt16>.size
        guard len >= expected else {
            close(fd)
            throw SpeechError.unavailable("Embedding table truncated (\(len) < \(expected) bytes).")
        }
        let ptr = mmap(nil, len, PROT_READ, MAP_PRIVATE, fd, 0)
        guard ptr != MAP_FAILED, let validPtr = ptr else {
            close(fd)
            throw SpeechError.unavailable("mmap failed for embedding table.")
        }
        self.fd = fd
        self.mappedPtr = validPtr
        self.mappedLength = len
    }

    deinit {
        munmap(mappedPtr, mappedLength)
        close(fd)
    }

    func rowPointer(for tokenID: Int) -> UnsafePointer<Float16>? {
        guard tokenID >= 0 && tokenID < Self.vocabSize else { return nil }
        let base = mappedPtr.assumingMemoryBound(to: Float16.self)
        return UnsafePointer(base.advanced(by: tokenID * Self.hiddenDim))
    }
}

/// Clean-room Apple Neural Engine runtime for `Qwen3-ASR-1.7B`: a Core AI encoder (`e17m.aimodel`, or Core ML
/// `e17m.mlmodelc` in the version before) and decoder (`chunk0..3.aimodel` + `head.aimodel`) with host-owned KV caches and idle auto-unload.
@available(iOS 27.0, macOS 27.0, *)
public actor Qwen3ASRANERuntime {
    public static let kvCapacity = 512
    public static let blockSize = 64
    public static let hiddenDim = 2_048
    private static let windowTokens = 104
    public static let numChunks = 4
    public static let layersPerChunk = 7
    public static let numLayers = numChunks * layersPerChunk // 28
    public static let numKVHeads = 8
    public static let headDim = 128
    public static let headPartSize = 37_984
    public static let headParts = 4
    public static let ropeTheta: Double = 1_000_000.0

    // Precomputed static tensor binding names to avoid per-step String allocations in hot decode loops.
    // Note: CoreAI's `InferenceFunction.Inputs` (~Escapable) and `MutableViews` (~Copyable, ~Escapable)
    // cannot be stored across calls on `LoadedResources`, so bindings are constructed locally per run.
    private static let kInputNames: [String] = (0..<layersPerChunk).map { "k\($0)" }
    private static let vInputNames: [String] = (0..<layersPerChunk).map { "v\($0)" }
    private static let knOutputNames: [String] = (0..<layersPerChunk).map { "kn\($0)" }
    private static let vnOutputNames: [String] = (0..<layersPerChunk).map { "vn\($0)" }
    private static let headOutputNames: [String] = (0..<headParts).map { "l\($0)" }

    internal static func argmaxFP16(_ ptr: UnsafePointer<Float16>, count: Int) -> Int {
        Qwen3ASRANEArgmax.argmaxFP16(ptr, count: count)
    }

    private enum DecoderBlockMode {
        case prefill
        case decodeInit
        case decodeNext
    }

    private enum Encoder {
        case coreAI(AIModel, InferenceFunction)
        /// The version before, until the user downloads the new one.
        case coreML(MLModel)
    }

    private final class LoadedResources: @unchecked Sendable {
        let encoder: Encoder
        let embeddings: MMapEmbeddingTable
        let tokenizer: Qwen3ASRBPE
        let chunkModels: [AIModel]
        let chunkFunctions: [InferenceFunction]
        let headModel: AIModel
        let headV1: InferenceFunction

        // Reusable IOSurface tensors (zero per-call allocation)
        let mel: ANETensorBuffer      // [1, 128, 800]
        let km: ANETensorBuffer       // [1, 1, 1, 104], 0 for an audio token and -10000 for padding
        let emb: ANETensorBuffer      // [1, 104, 2048]
        let hiddenA: ANETensorBuffer
        let hiddenB: ANETensorBuffer
        let cosBuf: ANETensorBuffer
        let sinBuf: ANETensorBuffer
        let maskBuf: ANETensorBuffer
        let kvK: [ANETensorBuffer]    // 28 × [8, 512, 128]
        let kvV: [ANETensorBuffer]    // 28 × [8, 512, 128]
        let newK: [ANETensorBuffer]   // 7 × [8, 64, 128]
        let newV: [ANETensorBuffer]   // 7 × [8, 64, 128]
        let headIn: ANETensorBuffer   // [1, 2048, 1, 1]
        let headOut: [ANETensorBuffer] // 4 × [1, 37984, 1, 1]

        // Precomputed RoPE tables [kvCapacity, headDim]
        let ropeCos: [Float16]
        let ropeSin: [Float16]

        init(
            encoder: Encoder,
            embeddings: MMapEmbeddingTable,
            tokenizer: Qwen3ASRBPE,
            chunkModels: [AIModel],
            chunkFunctions: [InferenceFunction],
            headModel: AIModel,
            headV1: InferenceFunction,
            mel: ANETensorBuffer,
            km: ANETensorBuffer,
            emb: ANETensorBuffer,
            hiddenA: ANETensorBuffer,
            hiddenB: ANETensorBuffer,
            cosBuf: ANETensorBuffer,
            sinBuf: ANETensorBuffer,
            maskBuf: ANETensorBuffer,
            kvK: [ANETensorBuffer],
            kvV: [ANETensorBuffer],
            newK: [ANETensorBuffer],
            newV: [ANETensorBuffer],
            headIn: ANETensorBuffer,
            headOut: [ANETensorBuffer],
            ropeCos: [Float16],
            ropeSin: [Float16]
        ) {
            self.encoder = encoder
            self.embeddings = embeddings
            self.tokenizer = tokenizer
            self.chunkModels = chunkModels
            self.chunkFunctions = chunkFunctions
            self.headModel = headModel
            self.headV1 = headV1
            self.mel = mel
            self.km = km
            self.emb = emb
            self.hiddenA = hiddenA
            self.hiddenB = hiddenB
            self.cosBuf = cosBuf
            self.sinBuf = sinBuf
            self.maskBuf = maskBuf
            self.kvK = kvK
            self.kvV = kvV
            self.newK = newK
            self.newV = newV
            self.headIn = headIn
            self.headOut = headOut
            self.ropeCos = ropeCos
            self.ropeSin = ropeSin
        }
    }

    private let loader = Qwen3ASRANESingleFlight<LoadedResources>()
    private let turns = Qwen3ASRANETurns()
    private var idleUnloadTask: Task<Void, Never>?
    private var idleUnloadSeconds: TimeInterval
    private var lastTelemetryValue: Qwen3ASRANETelemetry?

    public init(idleUnloadSeconds: TimeInterval = 60) {
        self.idleUnloadSeconds = idleUnloadSeconds
    }

    public var isLoaded: Bool {
        get async { await loader.isLoaded }
    }

    public var lastTelemetry: Qwen3ASRANETelemetry? {
        lastTelemetryValue
    }

    /// Releases all Core AI / Core ML weights and IOSurface buffers immediately.
    public func unload() async {
        idleUnloadTask?.cancel()
        idleUnloadTask = nil
        await loader.reset()
    }

    /// Explicitly loads, specializes/compiles on ANE, and runs a 1-second warmup pass.
    /// Call from Settings foreground UI so first compilation (~30 s) never stalls dictation.
    public func prepareAndCompile(store: Qwen3ASRANEModelStore) async throws -> Double {
        let t0 = CFAbsoluteTimeGetCurrent()
        let res = try await ensureLoaded(store: store)
        // Warmup 1-second silent pass to finalize ANE execution pipeline.
        let silent = [Float](repeating: 0, count: Qwen3ASRMelSpectrogram.sampleRate)
        _ = try await turns.run {
            try await self.runChunkInference(
                resources: res,
                samples: silent[...],
                language: nil,
                systemPrompt: nil,
                maxNewTokens: 4
            )
        }
        scheduleIdleUnload()
        return CFAbsoluteTimeGetCurrent() - t0
    }

    /// Warm-reloads compiled weights in background (typically ~0.36 s once compiled).
    public func warmLoad(store: Qwen3ASRANEModelStore) async throws {
        _ = try await ensureLoaded(store: store)
        scheduleIdleUnload()
    }

    /// Transcribes a single audio chunk (`<= 14 s`) on Apple Neural Engine.
    /// Chunks take turns: the app's own recording and the keyboard's share one set of buffers.
    public func transcribeChunk(
        samples: ArraySlice<Float>,
        language: String?,
        systemPrompt: String?,
        store: Qwen3ASRANEModelStore
    ) async throws -> (text: String, telemetry: Qwen3ASRANETelemetry) {
        try await turns.run { try await self.transcribeInTurn(samples: samples, language: language, systemPrompt: systemPrompt, store: store) }
    }

    private func transcribeInTurn(
        samples: ArraySlice<Float>,
        language: String?,
        systemPrompt: String?,
        store: Qwen3ASRANEModelStore
    ) async throws -> (text: String, telemetry: Qwen3ASRANETelemetry) {
        let wasCold = !(await loader.isLoaded)
        let loadStart = CFAbsoluteTimeGetCurrent()
        let res = try await ensureLoaded(store: store)
        let loadMs = wasCold ? (CFAbsoluteTimeGetCurrent() - loadStart) * 1000.0 : 0.0
        var result = try await runChunkInference(
            resources: res,
            samples: samples,
            language: language,
            systemPrompt: systemPrompt,
            maxNewTokens: 160,
            loadMs: loadMs,
            wasColdLoad: wasCold
        )
        if Qwen3ASRANESpeechEngine.isSuspiciouslyShort(tokens: result.telemetry.decodeTokens, seconds: result.telemetry.audioSeconds, prompt: systemPrompt) {
            let plain = try await runChunkInference(resources: res, samples: samples, language: language, systemPrompt: nil, maxNewTokens: 160)
            if plain.telemetry.decodeTokens > result.telemetry.decodeTokens { result = plain }
        }
        lastTelemetryValue = result.telemetry
        scheduleIdleUnload()
        return result
    }

    private func scheduleIdleUnload() {
        idleUnloadTask?.cancel()
        guard idleUnloadSeconds > 0 else { return }
        let delayNs = UInt64(idleUnloadSeconds * 1_000_000_000)
        idleUnloadTask = Task { [weak self] in
            try? await Task.sleep(nanoseconds: delayNs)
            guard !Task.isCancelled else { return }
            await self?.unload()
        }
    }

    private func ensureLoaded(store: Qwen3ASRANEModelStore) async throws -> LoadedResources {
        try await loader.load {
            try await ModelLoad.run(LocalRecognitionChoice.qwen3_17B) { try await Self.loadResources(store: store) }
        }
    }

    private static func loadResources(store: Qwen3ASRANEModelStore) async throws -> LoadedResources {
        guard store.isDownloaded else {
            throw SpeechError.unavailable("Qwen3-ASR ANE model is not downloaded yet.")
        }

        let embeddings = try MMapEmbeddingTable(url: store.embedURL)
        let tokenizer = try Qwen3ASRBPECache.shared.tokenizer(for: store)

        // Load the encoder, decoder chunks + LM head with automatic nilError cache-eviction retry.
        let (encoder, chunkModels, chunkFunctions, headModel, headV1) = try await loadModelsWithRetry(store: store)

        // Pre-allocate reusable zero-copy IOSurface buffers.
        let mel = try ANETensorBuffer(shape: [1, Qwen3ASRMelSpectrogram.nMels, Qwen3ASRMelSpectrogram.windowFrames])
        let km = try ANETensorBuffer(shape: [1, 1, 1, Self.windowTokens])
        let emb = try ANETensorBuffer(shape: [1, Self.windowTokens, Self.hiddenDim])
        let hiddenA = try ANETensorBuffer(shape: [1, Self.hiddenDim, 1, Self.blockSize])
        let hiddenB = try ANETensorBuffer(shape: [1, Self.hiddenDim, 1, Self.blockSize])
        let cosBuf = try ANETensorBuffer(shape: [Self.blockSize, Self.headDim])
        let sinBuf = try ANETensorBuffer(shape: [Self.blockSize, Self.headDim])
        let maskBuf = try ANETensorBuffer(shape: [Self.blockSize, Self.kvCapacity + Self.blockSize])

        var kvK: [ANETensorBuffer] = []
        var kvV: [ANETensorBuffer] = []
        kvK.reserveCapacity(Self.numLayers)
        kvV.reserveCapacity(Self.numLayers)
        for _ in 0..<Self.numLayers {
            kvK.append(try ANETensorBuffer(shape: [Self.numKVHeads, Self.kvCapacity, Self.headDim]))
            kvV.append(try ANETensorBuffer(shape: [Self.numKVHeads, Self.kvCapacity, Self.headDim]))
        }

        var newK: [ANETensorBuffer] = []
        var newV: [ANETensorBuffer] = []
        newK.reserveCapacity(Self.layersPerChunk)
        newV.reserveCapacity(Self.layersPerChunk)
        for _ in 0..<Self.layersPerChunk {
            newK.append(try ANETensorBuffer(shape: [Self.numKVHeads, Self.blockSize, Self.headDim]))
            newV.append(try ANETensorBuffer(shape: [Self.numKVHeads, Self.blockSize, Self.headDim]))
        }

        let headIn = try ANETensorBuffer(shape: [1, Self.hiddenDim, 1, 1])
        var headOut: [ANETensorBuffer] = []
        headOut.reserveCapacity(Self.headParts)
        for _ in 0..<Self.headParts {
            headOut.append(try ANETensorBuffer(shape: [1, Self.headPartSize, 1, 1]))
        }

        let (ropeCos, ropeSin) = Self.buildRoPETables()

        return LoadedResources(
            encoder: encoder,
            embeddings: embeddings,
            tokenizer: tokenizer,
            chunkModels: chunkModels,
            chunkFunctions: chunkFunctions,
            headModel: headModel,
            headV1: headV1,
            mel: mel,
            km: km,
            emb: emb,
            hiddenA: hiddenA,
            hiddenB: hiddenB,
            cosBuf: cosBuf,
            sinBuf: sinBuf,
            maskBuf: maskBuf,
            kvK: kvK,
            kvV: kvV,
            newK: newK,
            newV: newV,
            headIn: headIn,
            headOut: headOut,
            ropeCos: ropeCos,
            ropeSin: ropeSin
        )
    }

    private static func loadModelsWithRetry(
        store: Qwen3ASRANEModelStore
    ) async throws -> (Encoder, [AIModel], [InferenceFunction], AIModel, InferenceFunction) {
        do {
            return try await loadModelsOnce(store: store)
        } catch {
            // Core AI caches can become invalid after iOS updates, app reinstalls, or low-disk purge (<15 GB).
            Self.clearCoreAICaches()
            return try await loadModelsOnce(store: store)
        }
    }

    private static func loadEncoder(store: Qwen3ASRANEModelStore) async throws -> Encoder {
        if store.isOlder {
            let configuration = MLModelConfiguration()
            configuration.computeUnits = LocalEngines.encoderUnits
            return .coreML(try await MLModel.load(contentsOf: store.encoderURL, configuration: configuration))
        }
        let unit: ComputeUnitKind = LocalEngines.encoderUnits == .cpuAndGPU ? .gpu : .neuralEngine
        let model = try await AIModel(contentsOf: store.encoderURL, options: SpecializationOptions(preferredComputeUnitKind: unit))
        guard let main = try model.loadFunction(named: "main") else {
            throw SpeechError.unavailable("Missing main function in e17m.aimodel")
        }
        return .coreAI(model, main)
    }

    private static func loadModelsOnce(
        store: Qwen3ASRANEModelStore
    ) async throws -> (Encoder, [AIModel], [InferenceFunction], AIModel, InferenceFunction) {
        let encoder = try await loadEncoder(store: store)
        let decoderDir = store.decoderDirectoryURL
        let opts = SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
        var models: [AIModel] = []
        var functions: [InferenceFunction] = []
        models.reserveCapacity(Self.numChunks)
        functions.reserveCapacity(Self.numChunks)

        for idx in 0..<Self.numChunks {
            let chunkURL = decoderDir.appendingPathComponent("chunk\(idx).aimodel", isDirectory: true)
            let m = try await AIModel(contentsOf: chunkURL, options: opts)
            guard let fn = try m.loadFunction(named: "p64") else {
                throw SpeechError.unavailable("Missing p64 function in chunk\(idx).aimodel")
            }
            models.append(m)
            functions.append(fn)
        }

        let headURL = decoderDir.appendingPathComponent("head.aimodel", isDirectory: true)
        let headModel = try await AIModel(contentsOf: headURL, options: opts)
        guard let headV1 = try headModel.loadFunction(named: "v1") else {
            throw SpeechError.unavailable("Missing v1 function in head.aimodel")
        }

        return (encoder, models, functions, headModel, headV1)
    }

    private static func clearCoreAICaches() {
        let fm = FileManager.default
        if let caches = fm.urls(for: .cachesDirectory, in: .userDomainMask).first {
            for candidate in ["coreai-cache", "com.apple.CoreAI", "com.apple.e5rt"] {
                let url = caches.appendingPathComponent(candidate, isDirectory: true)
                if fm.fileExists(atPath: url.path) {
                    try? fm.removeItem(at: url)
                }
            }
        }
    }

    private static func buildRoPETables() -> ([Float16], [Float16]) {
        let half = headDim / 2 // 64
        var invFreq = [Double](repeating: 0, count: half)
        for j in 0..<half {
            invFreq[j] = 1.0 / pow(ropeTheta, Double(2 * j) / Double(headDim))
        }
        var cosTable = [Float16](repeating: 0, count: kvCapacity * headDim)
        var sinTable = [Float16](repeating: 0, count: kvCapacity * headDim)
        for pos in 0..<kvCapacity {
            let row = pos * headDim
            for j in 0..<half {
                let angle = Double(pos) * invFreq[j]
                let c = Float16(cos(angle))
                let s = Float16(sin(angle))
                cosTable[row + j] = c
                cosTable[row + half + j] = c
                sinTable[row + j] = s
                sinTable[row + half + j] = s
            }
        }
        return (cosTable, sinTable)
    }

    private func encodeAudioWindows(
        resources: LoadedResources,
        samples: ArraySlice<Float>
    ) async throws -> (embeddings: [Float16], tokenCount: Int) {
        let windowSamples = Qwen3ASRMelSpectrogram.windowFrames * Qwen3ASRMelSpectrogram.hopLength // 128,000 (8 s)
        var allAudioEmbeddings: [Float16] = []
        var totalTokens = 0

        var cursor = samples.startIndex
        let end = samples.endIndex
        while cursor < end {
            let sliceEnd = min(end, cursor + windowSamples)
            let window = Qwen3ASRMelSpectrogram.extractWindow(samples: samples[cursor..<sliceEnd])
            cursor = sliceEnd
            guard window.validAudioTokens > 0 else { continue }

            guard case .coreML(let encoder) = resources.encoder else {
                resources.mel.withFloat16Pointer { mel in
                    for i in 0..<window.mel.count { mel[i] = Float16(window.mel[i]) }
                }
                resources.km.withFloat16Pointer { km in
                    for i in 0..<Self.windowTokens { km[i] = i < window.validAudioTokens ? 0 : -10000 }
                }
                try await runEncoder(resources: resources)
                resources.emb.withReadOnlyFloat16Pointer { emb in
                    allAudioEmbeddings.append(contentsOf: UnsafeBufferPointer(start: emb, count: window.validAudioTokens * Self.hiddenDim))
                }
                totalTokens += window.validAudioTokens
                continue
            }

            let melArray = try MLMultiArray(shape: [1, 128, 800], dataType: .float16)
            let melPtr = melArray.dataPointer.assumingMemoryBound(to: Float16.self)
            let nMels = Qwen3ASRMelSpectrogram.nMels
            let windowFrames = Qwen3ASRMelSpectrogram.windowFrames
            let validFrames = min(window.validFrames, windowFrames)
            let rowStride = melArray.strides.count >= 2 ? melArray.strides[1].intValue : windowFrames
            let colStride = melArray.strides.count >= 3 ? melArray.strides[2].intValue : 1
            if colStride == 1 && validFrames > 0 {
                let converted = window.mel.withUnsafeBufferPointer { srcBuf -> Bool in
                    guard let srcBase = srcBuf.baseAddress else { return false }
                    var src = vImage_Buffer(
                        data: UnsafeMutableRawPointer(mutating: srcBase),
                        height: vImagePixelCount(nMels),
                        width: vImagePixelCount(validFrames),
                        rowBytes: windowFrames * MemoryLayout<Float>.size
                    )
                    var dst = vImage_Buffer(
                        data: melArray.dataPointer,
                        height: vImagePixelCount(nMels),
                        width: vImagePixelCount(validFrames),
                        rowBytes: rowStride * MemoryLayout<Float16>.size
                    )
                    return vImageConvert_PlanarFtoPlanar16F(&src, &dst, 0) == kvImageNoError
                }
                if converted {
                    if validFrames < windowFrames {
                        let tailBytes = (windowFrames - validFrames) * MemoryLayout<Float16>.size
                        for m in 0..<nMels {
                            memset(melPtr.advanced(by: m * rowStride + validFrames), 0, tailBytes)
                        }
                    }
                } else {
                    for i in 0..<window.mel.count {
                        melPtr[i] = Float16(window.mel[i])
                    }
                }
            } else if validFrames == 0 {
                memset(melArray.dataPointer, 0, nMels * rowStride * MemoryLayout<Float16>.size)
            } else {
                for i in 0..<window.mel.count {
                    melPtr[i] = Float16(window.mel[i])
                }
            }

            // The smaller encoder names its mask and output differently and takes one mask row per audio token.
            let small = encoder.modelDescription.inputDescriptionsByName["attention_mask"] != nil
            let maskRows = small ? 104 : 1
            let kmArray = try MLMultiArray(shape: [1, 1, NSNumber(value: maskRows), 104], dataType: .float16)
            let kmPtr = kmArray.dataPointer.assumingMemoryBound(to: Float16.self)
            let maskNeg = Float16(-10000.0)
            let maskStride = kmArray.strides[2].intValue
            for row in 0..<maskRows {
                for i in 0..<104 {
                    kmPtr[row * maskStride + i] = i < window.validAudioTokens ? Float16(0.0) : maskNeg
                }
            }

            let provider = try MLDictionaryFeatureProvider(dictionary: [
                "mel": MLFeatureValue(multiArray: melArray),
                small ? "attention_mask" : "km": MLFeatureValue(multiArray: kmArray),
            ])
            let output = try await encoder.prediction(from: provider)
            guard let embArray = output.featureValue(for: small ? "audio_embeds" : "emb")?.multiArrayValue else {
                throw SpeechError.unavailable("Audio encoder output missing.")
            }

            let embPtr = embArray.dataPointer.assumingMemoryBound(to: Float16.self)
            let embRowStride = embArray.strides.count >= 2 ? embArray.strides[1].intValue : Self.hiddenDim
            let dimStride = embArray.strides.count >= 3 ? embArray.strides[2].intValue : 1

            let startCount = allAudioEmbeddings.count
            allAudioEmbeddings.reserveCapacity(startCount + window.validAudioTokens * Self.hiddenDim)
            if dimStride == 1 {
                for t in 0..<window.validAudioTokens {
                    let rowBase = embPtr.advanced(by: t * embRowStride)
                    let slice = UnsafeBufferPointer<Float16>(start: rowBase, count: Self.hiddenDim)
                    allAudioEmbeddings.append(contentsOf: slice)
                }
            } else {
                for t in 0..<window.validAudioTokens {
                    let baseIdx = t * embRowStride
                    for d in 0..<Self.hiddenDim {
                        allAudioEmbeddings.append(embPtr[baseIdx + d * dimStride])
                    }
                }
            }
            totalTokens += window.validAudioTokens
        }
        return (allAudioEmbeddings, totalTokens)
    }

    private func runChunkInference(
        resources: LoadedResources,
        samples: ArraySlice<Float>,
        language: String?,
        systemPrompt: String?,
        maxNewTokens: Int,
        loadMs: Double = 0,
        wasColdLoad: Bool = false
    ) async throws -> (text: String, telemetry: Qwen3ASRANETelemetry) {
        let totalStart = CFAbsoluteTimeGetCurrent()

        // 1. Audio encoder
        let encStart = CFAbsoluteTimeGetCurrent()
        let (audioEmbs, audioTokenCount) = try await encodeAudioWindows(resources: resources, samples: samples)
        let encoderMs = (CFAbsoluteTimeGetCurrent() - encStart) * 1000.0
        guard audioTokenCount > 0 else {
            throw SpeechError.noSpeech
        }

        // 2. Build prompt embeddings:
        // <|im_start|>system\n [optional context] <|im_end|>\n<|im_start|>user\n<|audio_start|> [audio] <|audio_end|><|im_end|>\n<|im_start|>assistant\n [optional language X<asr_text>]
        let systemHeader = [Qwen3ASRBPE.imStartID] + resources.tokenizer.encode("system\n")
        let userPrefix = [Qwen3ASRBPE.imEndID] + resources.tokenizer.encode("\n")
            + [Qwen3ASRBPE.imStartID] + resources.tokenizer.encode("user\n")
            + [Qwen3ASRBPE.audioStartID]
        let assistantSuffix = [Qwen3ASRBPE.audioEndID, Qwen3ASRBPE.imEndID]
            + resources.tokenizer.encode("\n")
            + [Qwen3ASRBPE.imStartID] + resources.tokenizer.encode("assistant\n")

        var forcedLangPrefixTokens: [Int] = []
        var forcedLangPrefixString = ""
        if let qwenLang = Qwen3ASRBPE.qwenLanguageName(for: language) {
            forcedLangPrefixString = "language \(qwenLang)\(Qwen3ASRBPE.asrTextTag)"
            forcedLangPrefixTokens = resources.tokenizer.encode("language \(qwenLang)") + [Qwen3ASRBPE.asrTextID]
        }

        let fixedOverhead = systemHeader.count + userPrefix.count + assistantSuffix.count + forcedLangPrefixTokens.count
        let maxPromptContextTokens = max(0, Self.kvCapacity - Self.blockSize - audioTokenCount - fixedOverhead - 110)

        var systemBodyTokens: [Int] = []
        if let rawSystem = systemPrompt?.trimmingCharacters(in: .whitespacesAndNewlines),
           !rawSystem.isEmpty,
           maxPromptContextTokens >= 12 {
            let encoded = resources.tokenizer.encode(rawSystem)
            systemBodyTokens = Array(encoded.prefix(maxPromptContextTokens))
        }

        let preAudioTokens = systemHeader + systemBodyTokens + userPrefix
        let postAudioTokens = assistantSuffix + forcedLangPrefixTokens
        let totalPromptTokens = preAudioTokens.count + audioTokenCount + postAudioTokens.count

        let usableSlots = Self.kvCapacity - Self.blockSize // 448
        guard totalPromptTokens < usableSlots - 4 else {
            throw SpeechError.unavailable("Audio chunk exceeded ANE KV capacity (\(totalPromptTokens) tokens).")
        }

        // Host KV IOSurfaces are zeroed once on allocation and masked for all positions >= startPos
        // via `maskBuf` (-10000.0), avoiding 56 MB of per-chunk zeroFill() traffic.

        // Flatten prompt embedding sequence [totalPromptTokens, 2048]
        var promptEmbs = [Float16](repeating: 0, count: totalPromptTokens * Self.hiddenDim)
        var writeRow = 0
        func appendTokenEmbeddings(_ ids: [Int]) {
            for id in ids {
                if let src = resources.embeddings.rowPointer(for: id) {
                    let dstOffset = writeRow * Self.hiddenDim
                    promptEmbs.withUnsafeMutableBufferPointer { dst in
                        _ = memcpy(dst.baseAddress!.advanced(by: dstOffset), src, Self.hiddenDim * 2)
                    }
                }
                writeRow += 1
            }
        }
        appendTokenEmbeddings(preAudioTokens)
        promptEmbs.withUnsafeMutableBufferPointer { dst in
            audioEmbs.withUnsafeBufferPointer { src in
                _ = memcpy(dst.baseAddress!.advanced(by: writeRow * Self.hiddenDim), src.baseAddress!, audioTokenCount * Self.hiddenDim * 2)
            }
        }
        writeRow += audioTokenCount
        appendTokenEmbeddings(postAudioTokens)

        // 3. Prefill in blocks of up to 64 tokens
        let prefillStart = CFAbsoluteTimeGetCurrent()
        var pos = 0
        while pos < totalPromptTokens {
            try Task.checkCancellation()
            let count = min(Self.blockSize, totalPromptTokens - pos)
            try await runDecoderBlock(
                resources: resources,
                startPos: pos,
                count: count,
                mode: .prefill,
                fillInput: { hiddenPtr in
                    // hiddenA layout: [1, 2048, 1, 64] -> index d * 64 + t
                    promptEmbs.withUnsafeBufferPointer { embBuf in
                        for t in 0..<count {
                            let rowBase = (pos + t) * Self.hiddenDim
                            for d in 0..<Self.hiddenDim {
                                hiddenPtr[d * Self.blockSize + t] = embBuf[rowBase + d]
                            }
                        }
                    }
                }
            )
            pos += count
        }

        let lastPrefillCol = (totalPromptTokens - 1) % Self.blockSize
        var nextToken = try await runLMHeadV1(resources: resources, columnIndex: lastPrefillCol)
        let prefillMs = (CFAbsoluteTimeGetCurrent() - prefillStart) * 1000.0
        let ttftMs = (CFAbsoluteTimeGetCurrent() - totalStart) * 1000.0

        // 4. Autoregressive greedy decode (1 token per p64 + head.v1 step)
        let decodeStart = CFAbsoluteTimeGetCurrent()
        var generated: [Int] = []
        let decodeLimit = min(maxNewTokens, Self.kvCapacity - pos - 1)
        var decodeBuffersInitialized = false, looped = false
        let seconds = Double(samples.count) / Double(Qwen3ASRMelSpectrogram.sampleRate)

        while !Qwen3ASRBPE.eosTokenIDs.contains(nextToken), generated.count < decodeLimit {
            try Task.checkCancellation()
            generated.append(nextToken)

            if let trimIndex = Qwen3ASRANERepetitionGuard.runawayTrimIndex(generated, audioSeconds: seconds, atLimit: generated.count == decodeLimit) {
                generated = Array(generated.prefix(trimIndex))
                looped = true
                break
            }

            let tok = nextToken
            let blockMode: DecoderBlockMode = decodeBuffersInitialized ? .decodeNext : .decodeInit
            decodeBuffersInitialized = true
            try await runDecoderBlock(
                resources: resources,
                startPos: pos,
                count: 1,
                mode: blockMode,
                fillInput: { hiddenPtr in
                    if let src = resources.embeddings.rowPointer(for: tok) {
                        for d in 0..<Self.hiddenDim {
                            hiddenPtr[d * Self.blockSize] = src[d]
                        }
                    }
                }
            )
            pos += 1
            nextToken = try await runLMHeadV1(resources: resources, columnIndex: 0)
        }
        // Half a sentence is never returned as the transcript; the recording is kept to try again. The warm-up asks for 4 tokens.
        if !looped, maxNewTokens > 4, !Qwen3ASRBPE.eosTokenIDs.contains(nextToken) {
            throw SpeechError.unavailable("recognition stopped before the end of speech")
        }
        let decodeMs = (CFAbsoluteTimeGetCurrent() - decodeStart) * 1000.0
        let totalMs = (CFAbsoluteTimeGetCurrent() - totalStart) * 1000.0

        let rawDecoded = forcedLangPrefixString + resources.tokenizer.decode(generated)
        let parsed = Qwen3ASRBPE.parseASRResponse(rawDecoded)

        let telemetry = Qwen3ASRANETelemetry(
            audioSeconds: Double(samples.count) / Double(Qwen3ASRMelSpectrogram.sampleRate),
            loadMs: loadMs,
            wasColdLoad: wasColdLoad,
            encoderMs: encoderMs,
            prefillMs: prefillMs,
            ttftMs: ttftMs,
            decodeMs: decodeMs,
            decodeTokens: generated.count,
            totalMs: totalMs,
            residentMB: Qwen3ASRANEMemory.residentFootprintMB(),
            availableMemMB: Qwen3ASRANEMemory.availableMemoryMB(),
            thermalState: Qwen3ASRANEMemory.thermalStateLabel(),
            language: parsed.language
        )
        return (parsed.text, telemetry)
    }

    private func runDecoderBlock(
        resources: LoadedResources,
        startPos: Int,
        count: Int,
        mode: DecoderBlockMode,
        fillInput: (UnsafeMutablePointer<Float16>) -> Void
    ) async throws {
        // Fill hiddenA input [1, 2048, 1, 64]
        switch mode {
        case .prefill, .decodeInit:
            resources.hiddenA.zeroFill()
            resources.hiddenA.withFloat16Pointer { ptr in
                fillInput(ptr)
            }
        case .decodeNext:
            // On incremental decode steps, only column 0 is read/attended; skip full 256 KB zeroFill().
            resources.hiddenA.withFloat16Pointer { ptr in
                fillInput(ptr)
            }
        }

        // Fill RoPE cos / sin [64, 128]
        resources.cosBuf.withFloat16Pointer { cosPtr in
            resources.sinBuf.withFloat16Pointer { sinPtr in
                let rowBytes = Self.headDim * 2
                resources.ropeCos.withUnsafeBufferPointer { rc in
                    resources.ropeSin.withUnsafeBufferPointer { rs in
                        switch mode {
                        case .decodeNext:
                            // Only row 0 is active during single-token decode.
                            let p = min(Self.kvCapacity - 1, startPos)
                            _ = memcpy(cosPtr, rc.baseAddress!.advanced(by: p * Self.headDim), rowBytes)
                            _ = memcpy(sinPtr, rs.baseAddress!.advanced(by: p * Self.headDim), rowBytes)
                        case .prefill, .decodeInit:
                            for t in 0..<Self.blockSize {
                                let p = min(Self.kvCapacity - 1, startPos + (t < count ? t : max(0, count - 1)))
                                _ = memcpy(cosPtr.advanced(by: t * Self.headDim), rc.baseAddress!.advanced(by: p * Self.headDim), rowBytes)
                                _ = memcpy(sinPtr.advanced(by: t * Self.headDim), rs.baseAddress!.advanced(by: p * Self.headDim), rowBytes)
                            }
                        }
                    }
                }
            }
        }

        // Fill causal attention mask [64, 576]: [0..<512] history + [512..<576] current block
        let totalCols = Self.kvCapacity + Self.blockSize // 576
        let maskNeg = Float16(-10000.0)
        let maskZero = Float16(0.0)
        resources.maskBuf.withFloat16Pointer { mPtr in
            switch mode {
            case .decodeNext:
                // Incremental O(1) mask update: unlock the single history slot written on the prior step.
                let unlockedSlot = startPos - 1
                if unlockedSlot >= 0 && unlockedSlot < Self.kvCapacity {
                    mPtr[unlockedSlot] = maskZero
                }
            case .prefill, .decodeInit:
                for r in 0..<Self.blockSize {
                    let rowBase = r * totalCols
                    for c in 0..<totalCols {
                        mPtr[rowBase + c] = maskNeg
                    }
                    if r < count {
                        for c in 0..<startPos {
                            mPtr[rowBase + c] = maskZero
                        }
                        for c in 0...r {
                            mPtr[rowBase + Self.kvCapacity + c] = maskZero
                        }
                    } else {
                        // Self-attend on padding rows to avoid all-masked softmax NaN.
                        mPtr[rowBase + Self.kvCapacity + r] = maskZero
                    }
                }
            }
        }

        // Run 4 chunks with hiddenA <-> hiddenB ping-pong
        for chunkIdx in 0..<Self.numChunks {
            let inBuf = (chunkIdx % 2 == 0) ? resources.hiddenA : resources.hiddenB
            let outBuf = (chunkIdx % 2 == 0) ? resources.hiddenB : resources.hiddenA
            let layerBase = chunkIdx * Self.layersPerChunk

            try await runSingleChunk(
                resources: resources,
                chunkIdx: chunkIdx,
                inHidden: inBuf,
                outHidden: outBuf
            )

            // Host-owned KV insertion: copy `count` new rows into KV slot `startPos..<(startPos + count)`
            let copyBytes = count * Self.headDim * 2
            let dstRowOffset = startPos * Self.headDim
            for localLayer in 0..<Self.layersPerChunk {
                let gLayer = layerBase + localLayer
                resources.newK[localLayer].withReadOnlyFloat16Pointer { srcK in
                    resources.kvK[gLayer].withFloat16Pointer { dstK in
                        for h in 0..<Self.numKVHeads {
                            let sOff = h * Self.blockSize * Self.headDim
                            let dOff = h * Self.kvCapacity * Self.headDim + dstRowOffset
                            _ = memcpy(dstK.advanced(by: dOff), srcK.advanced(by: sOff), copyBytes)
                        }
                    }
                }
                resources.newV[localLayer].withReadOnlyFloat16Pointer { srcV in
                    resources.kvV[gLayer].withFloat16Pointer { dstV in
                        for h in 0..<Self.numKVHeads {
                            let sOff = h * Self.blockSize * Self.headDim
                            let dOff = h * Self.kvCapacity * Self.headDim + dstRowOffset
                            _ = memcpy(dstV.advanced(by: dOff), srcV.advanced(by: sOff), copyBytes)
                        }
                    }
                }
            }
        }
    }

    private func runEncoder(resources: LoadedResources) async throws {
        guard case .coreAI(_, let encoder) = resources.encoder else { return }
        let mel = resources.mel, km = resources.km, emb = resources.emb
        let sm = mel.surface, sk = km.surface, se = emb.surface
        var inputs = InferenceFunction.Inputs()
        inputs.insert(_overrideLifetime(NDArray.RawView(ioSurface: sm, scalarType: mel.scalarType, shape: mel.shape, strides: mel.strides), borrowing: resources), for: "mel")
        inputs.insert(_overrideLifetime(NDArray.RawView(ioSurface: sk, scalarType: km.scalarType, shape: km.shape, strides: km.strides), borrowing: resources), for: "km")
        var outputs = InferenceFunction.MutableViews()
        outputs.insert(_overrideLifetime(NDArray.MutableRawView(ioSurface: se, scalarType: emb.scalarType, shape: emb.shape, strides: emb.strides), borrowing: resources), for: "emb")
        _ = try await encoder.run(inputs: inputs, outputViews: outputs)
    }

    private func runSingleChunk(
        resources: LoadedResources,
        chunkIdx: Int,
        inHidden: ANETensorBuffer,
        outHidden: ANETensorBuffer
    ) async throws {
        let fn = resources.chunkFunctions[chunkIdx]
        let layerBase = chunkIdx * Self.layersPerChunk
        var inputs = InferenceFunction.Inputs()
        do {
            let sx = inHidden.surface
            inputs.insert(_overrideLifetime(NDArray.RawView(ioSurface: sx, scalarType: inHidden.scalarType, shape: inHidden.shape, strides: inHidden.strides), borrowing: resources), for: "x")
            let sc = resources.cosBuf.surface
            inputs.insert(_overrideLifetime(NDArray.RawView(ioSurface: sc, scalarType: resources.cosBuf.scalarType, shape: resources.cosBuf.shape, strides: resources.cosBuf.strides), borrowing: resources), for: "cos")
            let ss = resources.sinBuf.surface
            inputs.insert(_overrideLifetime(NDArray.RawView(ioSurface: ss, scalarType: resources.sinBuf.scalarType, shape: resources.sinBuf.shape, strides: resources.sinBuf.strides), borrowing: resources), for: "sin")
            let sm = resources.maskBuf.surface
            inputs.insert(_overrideLifetime(NDArray.RawView(ioSurface: sm, scalarType: resources.maskBuf.scalarType, shape: resources.maskBuf.shape, strides: resources.maskBuf.strides), borrowing: resources), for: "mask")
        }

        for l in 0..<Self.layersPerChunk {
            let k = resources.kvK[layerBase + l], sk = k.surface
            let v = resources.kvV[layerBase + l], sv = v.surface
            inputs.insert(_overrideLifetime(NDArray.RawView(ioSurface: sk, scalarType: k.scalarType, shape: k.shape, strides: k.strides), borrowing: resources), for: Self.kInputNames[l])
            inputs.insert(_overrideLifetime(NDArray.RawView(ioSurface: sv, scalarType: v.scalarType, shape: v.shape, strides: v.strides), borrowing: resources), for: Self.vInputNames[l])
        }

        var outputs = InferenceFunction.MutableViews()
        do {
            let sy = outHidden.surface
            outputs.insert(_overrideLifetime(NDArray.MutableRawView(ioSurface: sy, scalarType: outHidden.scalarType, shape: outHidden.shape, strides: outHidden.strides), borrowing: resources), for: "y")
        }
        for l in 0..<Self.layersPerChunk {
            let kn = resources.newK[l], skn = kn.surface
            let vn = resources.newV[l], svn = vn.surface
            outputs.insert(_overrideLifetime(NDArray.MutableRawView(ioSurface: skn, scalarType: kn.scalarType, shape: kn.shape, strides: kn.strides), borrowing: resources), for: Self.knOutputNames[l])
            outputs.insert(_overrideLifetime(NDArray.MutableRawView(ioSurface: svn, scalarType: vn.scalarType, shape: vn.shape, strides: vn.strides), borrowing: resources), for: Self.vnOutputNames[l])
        }

        _ = try await fn.run(inputs: inputs, outputViews: outputs)
    }

    private func runLMHeadV1(resources: LoadedResources, columnIndex: Int) async throws -> Int {
        // After 4 chunks (even), final hidden state lives in hiddenA [1, 2048, 1, 64].
        resources.hiddenA.withReadOnlyFloat16Pointer { hPtr in
            resources.headIn.withFloat16Pointer { outPtr in
                for d in 0..<Self.hiddenDim {
                    outPtr[d] = hPtr[d * Self.blockSize + columnIndex]
                }
            }
        }

        var inputs = InferenceFunction.Inputs()
        do {
            let hi = resources.headIn, s = hi.surface
            inputs.insert(_overrideLifetime(NDArray.RawView(ioSurface: s, scalarType: hi.scalarType, shape: hi.shape, strides: hi.strides), borrowing: resources), for: "x")
        }

        var outputs = InferenceFunction.MutableViews()
        for p in 0..<Self.headParts {
            let buf = resources.headOut[p], s = buf.surface
            outputs.insert(_overrideLifetime(NDArray.MutableRawView(ioSurface: s, scalarType: buf.scalarType, shape: buf.shape, strides: buf.strides), borrowing: resources), for: Self.headOutputNames[p])
        }

        _ = try await resources.headV1.run(inputs: inputs, outputViews: outputs)

        // Vectorized SIMD8<Float16> greedy argmax across all 4 × 37,984 = 151,936 logits
        var bestVal: Float = -.greatestFiniteMagnitude
        var bestIdx = Qwen3ASRBPE.imEndID
        for p in 0..<Self.headParts {
            let baseOffset = p * Self.headPartSize
            resources.headOut[p].withReadOnlyFloat16Pointer { lPtr in
                let localBest = Self.argmaxFP16(lPtr, count: Self.headPartSize)
                let v = Float(lPtr[localBest])
                if v > bestVal {
                    bestVal = v
                    bestIdx = baseOffset + localBest
                }
            }
        }
        return bestIdx
    }
}

#endif
