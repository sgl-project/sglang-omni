#if canImport(CoreAI)
import CoreAI
import Foundation
import IOSurface

// The clean-up model on Core AI (iOS 27), behind CleanDecoder so CoreMLClean runs it unchanged. Directory:
//   chunk_<a>-<b>.aimodel  layers a...b, functions t<T> for T rows: x (1, hidden, 1, T), cos/sin (T, headDim),
//                          mask (1, positions), k<j>/v<j> (KV heads, positions, headDim) -> y, k<j>_new/v<j>_new
//                          and, for shorter histories, t<T>k<K>: the same with K positions; the shortest that holds the history runs
//   head.aimodel           final norm and lm_head, functions t<T> for the sizes that need tokens: x -> logits (T, vocab)
// The KV lives in buffers this class owns; each call returns its new rows, copied in here after it.
@available(iOS 27.0, macOS 27.0, *)
final class CoreAIDecoder: CleanDecoder {
    let maxLen: Int, hidden: Int
    let q: Int  // the most rows that return tokens
    let canVerify = true
    private let lengths: [Int]  // history positions a call can read, ascending; the last is maxLen
    private let sizes: [Int]  // rows per call, ascending; those above q return no tokens
    private let theta: Double, headDim: Int
    private let ropeCos: [Float16], ropeSin: [Float16]
    private var argmaxScratch: [Float] = []
    private let masks: [Buffer]  // one for each of `lengths`
    private var histories: [[Buffer]]  // for each of `lengths`, the history at that size once it was needed; only `length` holds data
    private var length = 0
    var positions: Int { lengths[length] }  // what the last call could read
    private let history: [[(InferenceFunction, String)]]  // for each of `lengths`, the inputs that say how kv is laid out
    private var entries: [Int: Entry] = [:]
    private var last: (logits: Buffer, row: Int)?  // where the last call left its last row's logits

    /// One call size: every chunk's function and the buffers it reads and writes, then the head's.
    private struct Entry {
        let x: Buffer, cos: Buffer, sin: Buffer, logits: Buffer?
        let kvNew: [Buffer]
        let steps: [[Step]]  // one list for each of `lengths`
    }
    struct Step: @unchecked Sendable {
        let function: InferenceFunction
        let inputs: [(String, Buffer)], outputs: [(String, Buffer)]
        var kv: Range<Int> = 0..<0, kvNames: [String] = []  // which history tensors it reads

        func run(_ history: [Buffer] = []) async throws {
            var reads = InferenceFunction.Inputs(), writes = InferenceFunction.MutableViews()
            for (n, b) in inputs + zip(kvNames, history[kv]) {
                let s = b.surface  // held by self or the caller until the call ends
                reads.insert(unsafe _overrideLifetime(NDArray.RawView(ioSurface: s, scalarType: .float16, shape: b.shape, strides: b.strides), borrowing: self), for: n)
            }
            for (n, b) in outputs {
                let s = b.surface
                writes.insert(unsafe _overrideLifetime(NDArray.MutableRawView(ioSurface: s, scalarType: .float16, shape: b.shape, strides: b.strides), borrowing: self), for: n)
            }
            _ = try await function.run(inputs: reads, outputViews: writes)
        }
    }

    init(models: URL, theta: Double, loaded: (Double) -> Void = { _ in }) throws {
        let names = try CoreMLDecoder.spans(in: models, prefix: "chunk_", suffix: ".aimodel", inclusive: true)
        let chunks = try names.enumerated().map { i, name in
            defer { loaded(Double(i + 1) / Double(names.count + 1)) }
            return try Self.load(models.appendingPathComponent(name))
        }
        let head = try Self.load(models.appendingPathComponent("head.aimodel"))
        Self.keepCacheOutOfBackups()
        loaded(1)
        func sizes(_ f: [String: InferenceFunction]) -> [Int] { f.keys.compactMap { $0.hasPrefix("t") ? Int($0.dropFirst()) : nil }.sorted() }
        let all = sizes(chunks[0])
        guard let least = all.first, let q = sizes(head).last, all.contains(q), let f0 = chunks[0]["t\(least)"] else {
            throw CoreMLDecoder.fail("no usable call size in \(models.lastPathComponent)")
        }
        let full = try Buffer(f0, "mask").shape[1], prefix = "t\(least)k"
        let lengths = chunks[0].keys.compactMap { $0.hasPrefix(prefix) ? Int($0.dropFirst(prefix.count)) : nil }.filter { $0 < full }.sorted() + [full]
        let masks = try lengths.map { k in try Buffer(k == full ? f0 : chunks[0]["\(prefix)\(k)"]!, "mask") }
        let history = try lengths.map { k in
            try chunks.flatMap { c -> [(InferenceFunction, String)] in
                guard let f = c["t\(least)" + (k == full ? "" : "k\(k)")] else { throw CoreMLDecoder.fail("a chunk lacks t\(least) for \(k) positions") }
                return f.descriptor.inputNames.filter(Self.isKV).map { (f, $0) }
            }
        }
        for t in all {
            let byLength = try lengths.map { k in
                let name = "t\(t)" + (k == full ? "" : "k\(k)")
                return try chunks.map { c -> InferenceFunction in
                    guard let f = c[name] else { throw CoreMLDecoder.fail("a chunk lacks \(name)") }
                    return f
                }
            }
            let fs = byLength.last!
            let x = try Buffer(fs[0], "x"), cos = try Buffer(fs[0], "cos"), sin = try Buffer(fs[0], "sin")
            var y = x, new: [Buffer] = [], steps = [[Step]](repeating: [], count: lengths.count), at = 0
            for (i, f) in fs.enumerated() {
                let names = f.descriptor.inputNames.filter(Self.isKV)
                let made = try names.map { try Buffer(f, $0 + "_new", output: true) }
                let out = try Buffer(f, "y", output: true)
                for n in lengths.indices {
                    steps[n].append(Step(function: byLength[n][i], inputs: [("x", y), ("mask", masks[n]), ("cos", cos), ("sin", sin)],
                                         outputs: [("y", out)] + zip(names.map { $0 + "_new" }, made), kv: at..<at + names.count, kvNames: names))
                }
                new += made; at += names.count; y = out
            }
            var logits: Buffer?
            if let f = head["t\(t)"] {
                let l = try Buffer(f, "logits", output: true)
                for n in steps.indices { steps[n].append(Step(function: f, inputs: [("x", y)], outputs: [("logits", l)])) }
                logits = l
            } else if t < q { throw CoreMLDecoder.fail("the head lacks t\(t)") }
            entries[t] = Entry(x: x, cos: cos, sin: sin, logits: logits, kvNew: new, steps: steps)
        }
        (self.lengths, self.sizes, self.q, self.theta, self.masks, self.history) = (lengths, all, q, theta, masks, history)
        histories = lengths.map { _ in [] }
        maxLen = full
        hidden = entries[least]!.x.shape[1]
        headDim = entries[least]!.cos.shape[1]
        let (rc, rs) = CoreMLDecoder.makeRopeTable(maxLen: full, headDim: headDim, theta: theta)
        ropeCos = rc
        ropeSin = rs
        histories[0] = try history[0].map { try Buffer($0, $1) }
    }

    /// Moves the history to the shortest length that holds rows up to `end`, keeping those before `start`. Core AI wants each
    /// tensor to fill its surface, and holds on to the surfaces of a function's last call, so the old ones are emptied, not freed.
    private func resize(keeping start: Int, end: Int) throws {
        let l = lengths.firstIndex { $0 >= end }!
        guard l != length else { return }
        if histories[l].isEmpty { histories[l] = try history[l].map { try Buffer($0, $1) } }
        for (from, to) in zip(histories[length], histories[l]) {
            to.surface.setPurgeable([], oldState: nil)
            for h in 0..<to.shape[0] { (to.p + h * to.strides[0]).update(from: from.p + h * from.strides[0], count: start * to.strides[1]) }
            from.surface.setPurgeable(.purgeableEmpty, oldState: nil)
        }
        length = l
    }

    func history(_ n: Int, filling: Bool, _ body: (UnsafeMutableRawBufferPointer) throws -> Void) throws -> Bool {
        if filling { try resize(keeping: 0, end: n) }
        for b in histories[length] {
            for h in 0..<b.shape[0] { try body(.init(start: b.p + h * b.strides[0], count: n * b.strides[1] * 2)) }
        }
        return true
    }

    static func isKV(_ n: String) -> Bool { (n.hasPrefix("k") || n.hasPrefix("v")) && Int(n.dropFirst()) != nil }

    /// Every function of one package on the Neural Engine. The first load compiles it. iOS may drop a compiled model
    /// and keep its cache entry; its functions then fail to load, so the entry is deleted and compiled again, once.
    static func load(_ url: URL) throws -> [String: InferenceFunction] {
        // Not dropped under storage pressure, which breaks a load; gone with the model file.
        let policy = AIModelCache.Policy(purgeConditions: .sourceAssetChangedOrDeleted)
        let options = SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
        func functions() throws -> [String: InferenceFunction] {
            let t0 = Date(), cached = (try? AIModelCache.default.model(for: url, options: options)) != nil
            let m = try blocking { try await AIModel.specialize(contentsOf: url, options: options, cachePolicy: policy) }
            var f: [String: InferenceFunction] = [:]
            for n in m.functionNames {
                guard let x = try m.loadFunction(named: n) else { throw CoreMLDecoder.fail("\(url.lastPathComponent) has no \(n)") }
                f[n] = x
            }
            CoreMLDecoder.trace?("load \(url.lastPathComponent) \(cached ? "cached" : "compiled") \(Int(Date().timeIntervalSince(t0) * 1000)) ms")
            return f
        }
        guard FileManager.default.fileExists(atPath: url.path) else { throw CoreMLDecoder.fail("no \(url.lastPathComponent)") }
        do { return try functions() } catch {
            CoreMLDecoder.trace?("load \(url.lastPathComponent) failed, compiling again: \(error)")
            try AIModelCache.default.deleteEntries(for: url)
            return try functions()
        }
    }

    /// Core AI keeps a full copy of the weights in Application Support, which iOS backs up; it can be compiled again.
    private static func keepCacheOutOfBackups() {
        guard var cache = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first?.appendingPathComponent("coreai-cache") else { return }
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        try? cache.setResourceValues(values)
    }

    /// The rows each prefill call takes: as few calls as the largest size allows.
    static func split(_ n: Int, most: Int) -> [Int] { stride(from: 0, to: n, by: most).map { min(most, n - $0) } }

    func reset() {}  // attention reads only positions before the current one, and those are written again first

    func prefill(_ rows: ArraySlice<[Float16]>, start: Int) throws -> Int {
        guard !rows.isEmpty, start + rows.count <= maxLen else { throw CoreMLDecoder.fail("prefill of \(rows.count) at \(start) does not fit \(maxLen)") }
        var at = rows.startIndex, next: Int?
        for n in Self.split(rows.count, most: sizes.last!) {
            next = try step(rows[at..<at + n], start: start + at - rows.startIndex, all: false).last
            at += n
        }
        return try next ?? token(after: (rows.count - 1) % sizes.last!)
    }

    /// The token after one row of a call too large for the head: the smallest head reads that row alone, so the layers do not run again.
    private func token(after row: Int) throws -> Int {
        let from = entries[sizes.last!]!.steps[0].last!.outputs[0].1, head = entries[sizes[0]]!.steps[0].last!, x = head.inputs[0].1
        x.clear()
        for c in 0..<hidden { x.p[c * x.strides[1]] = from.p[c * from.strides[1] + row] }
        try Self.blocking { try await head.run() }
        let l = entries[sizes[0]]!.logits!
        last = (l, 0)
        return CoreMLDecoder.argmax(l.p, l.shape[1], scratch: &argmaxScratch)
    }

    func decode(_ row: [Float16], pos: Int) throws -> Int { try verify([row][...], start: pos)[0] }

    func verify(_ rows: ArraySlice<[Float16]>, start: Int) throws -> [Int] {
        guard !rows.isEmpty, rows.count <= q, start + rows.count <= maxLen else {
            throw CoreMLDecoder.fail("verify of \(rows.count) at \(start) does not fit q \(q) and \(maxLen) positions")
        }
        return try step(rows, start: start, all: true)
    }

    /// Runs rows at start...; the greedy token after the last row or, with `all`, after each. None above q rows.
    private func step(_ rows: ArraySlice<[Float16]>, start: Int, all: Bool) throws -> [Int] {
        let t = sizes.first { $0 >= rows.count }!, e = entries[t]!
        e.x.clear()
        let across = e.x.strides[1]
        for (j, row) in rows.enumerated() { for c in 0..<hidden { e.x.p[c * across + j] = row[c] } }
        ropeCos.withUnsafeBufferPointer { rc in
            ropeSin.withUnsafeBufferPointer { rs in
                let cosStride = e.cos.strides[0]
                let sinStride = e.sin.strides[0]
                for j in 0..<t {
                    let pos = min(start + j, maxLen - 1)
                    (e.cos.p + j * cosStride).update(from: rc.baseAddress! + pos * headDim, count: headDim)
                    (e.sin.p + j * sinStride).update(from: rs.baseAddress! + pos * headDim, count: headDim)
                }
            }
        }
        try resize(keeping: start, end: start + rows.count)
        let mask = masks[length], steps = e.steps[length], kv = histories[length]
        mask.p.update(repeating: 0, count: start)
        (mask.p + start).update(repeating: -1e4, count: lengths[length] - start)
        try Self.blocking { for s in steps { try await s.run(kv) } }
        for (to, new) in zip(kv, e.kvNew) {
            for h in 0..<to.shape[0] {
                (to.p + h * to.strides[0] + start * to.strides[1]).update(from: new.p + h * new.strides[0], count: rows.count * to.strides[1])
            }
        }
        last = e.logits.map { ($0, rows.count - 1) }
        guard let l = e.logits else { return [] }
        return ((all ? 0 : rows.count - 1)..<rows.count).map { CoreMLDecoder.argmax(l.p + $0 * l.strides[0], l.shape[1], scratch: &argmaxScratch) }
    }

    func lastLogits(_ ids: [Int]) -> [Float]? {
        last.map { l in ids.map { Float(l.logits.p[l.row * l.logits.strides[0] + $0]) } }
    }

    private final class Box<T>: @unchecked Sendable { var result: Result<T, Error>! }

    /// The model queue is a plain dispatch queue, so it may wait here for Core AI's async calls.
    static func blocking<T>(_ body: @escaping @Sendable () async throws -> T) throws -> T {
        let box = Box<T>(), done = DispatchSemaphore(value: 0)
        Task.detached(priority: .userInitiated) {
            do { box.result = .success(try await body()) } catch { box.result = .failure(error) }
            done.signal()
        }
        done.wait()
        return try box.result.get()
    }

    /// A zeroed float16 tensor in an IOSurface with the layout the function asks for, so no call copies it.
    final class Buffer: @unchecked Sendable {
        let surface: IOSurface, shape: [Int], strides: [Int]
        var p: UnsafeMutablePointer<Float16> { surface.baseAddress.assumingMemoryBound(to: Float16.self) }

        init(_ f: InferenceFunction, _ name: String, output: Bool = false) throws {
            guard case .ndArray(let d)? = output ? f.descriptor.outputDescriptor(of: name) : f.descriptor.inputDescriptor(of: name),
                  d.scalarType == .float16, d.shape.count >= 2, d.preferredStrides.last == 1 else {
                throw CoreMLDecoder.fail("no float16 \(name)")
            }
            (shape, strides) = (d.shape, d.preferredStrides)
            let row = strides[shape.count - 2] * 2, height = (d.minimumByteCount + row - 1) / row
            let layout: [IOSurfacePropertyKey: Any] = [.width: shape.last!, .height: height, .bytesPerElement: 2, .bytesPerRow: row,
                                                       .allocSize: row * height, .pixelFormat: 0]
            // Autoreleased by IOSurface: without a pool here the KV (300 MB) outlives the decoder.
            guard let s = autoreleasepool(invoking: { IOSurface(properties: layout) }) else {
                throw CoreMLDecoder.fail("no memory for \(name)")
            }
            surface = s
            clear()
        }

        func clear() { memset(surface.baseAddress, 0, surface.allocationSize) }
    }
}
#endif
