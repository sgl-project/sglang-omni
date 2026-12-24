import Accelerate
import CoreML
import Foundation

/// What CoreMLClean needs from the model: rows of embeddings in at a position, greedy tokens out, the KV kept inside.
protocol CleanDecoder: AnyObject {
    var maxLen: Int { get }  // KV positions
    var q: Int { get }  // the most rows one `verify` takes
    var hidden: Int { get }
    var canVerify: Bool { get }
    func prefill(_ rows: ArraySlice<[Float16]>, start: Int) throws -> Int
    func decode(_ row: [Float16], pos: Int) throws -> Int
    func verify(_ rows: ArraySlice<[Float16]>, start: Int) throws -> [Int]
    func reset()
    /// The last call's logits of these tokens after its last row; nil when its head does not output them.
    func lastLogits(_ ids: [Int]) -> [Float]?
    /// Hands `body` the KV of positions 0..<n piece by piece, always in the same order, to be read or, when `filling`,
    /// written. False when this decoder cannot.
    func history(_ n: Int, filling: Bool, _ body: (UnsafeMutableRawBufferPointer) throws -> Void) throws -> Bool
}
extension CleanDecoder {
    func lastLogits(_ ids: [Int]) -> [Float]? { nil }
    func history(_ n: Int, filling: Bool, _ body: (UnsafeMutableRawBufferPointer) throws -> Void) throws -> Bool { false }
}

// A Qwen3 text decoder on Core ML, split into layer chunks (convert_decoder.py + merge.py, compiled to .mlmodelc):
//   dec_<a>-<b>.mlmodelc   layers a..<b with functions `prefill` (q tokens) and `decode` (1 token); the chunk that ends
//                          the stack also has the final norm and lm_head and outputs `logits` (of the `select`ed row)
//                          or `tokens` (the greedy token of every row, x4b_argmax.sh), the others `hidden`.
// The KV cache lives in one MLState per chunk. Shared by Qwen3-ASR (QwenASR) and the cleanup model (CoreMLClean).
// Each loaded function holds its own copy of the weights, so on iPhone the 4B cannot hold both (about 7 GB, the app
// limit is 6.4 GB). `.prefillOnly` never loads `decode` and runs single tokens through the q-token function, padded.
final class CoreMLDecoder: CleanDecoder {
    static let headDim = 128
    nonisolated(unsafe) static var trace: ((String) -> Void)?
    private var pre: [MLModel]?, dec: [MLModel]?
    private let load: (String) throws -> [MLModel]
    enum Load { case both, prefillOnly }
    let mode: Load
    let maxLen: Int  // KV positions, from the attention_mask input
    let q: Int  // tokens per prefill call
    let hidden: Int
    let theta: Double
    private let ropeCos: [Float16]
    private let ropeSin: [Float16]
    private var argmaxScratch: [Float] = []
    private var states: [MLState]?  // nil: make fresh ones from whichever function runs next
    var failLoads = 0  // tests: make the next n model loads throw
    /// The logits of the last call, when its head outputs them (nil after a `tokens` head). C6 reads the comma's.
    private var lastLogits: MLMultiArray?
    func lastLogits(_ ids: [Int]) -> [Float]? {
        lastLogits.map { l in
            let p = l.dataPointer.bindMemory(to: Float16.self, capacity: l.count)
            return ids.map { Float(p[$0]) }
        }
    }

    init(models: URL, theta: Double, units: MLComputeUnits = .cpuAndNeuralEngine, mode: Load = .both,
         loaded: @escaping (Double) -> Void = { _ in }) throws {
        func load(_ name: String, _ function: String) throws -> MLModel {
            let cfg = MLModelConfiguration()
            cfg.computeUnits = units
            cfg.functionName = function
            return try MLModel(contentsOf: models.appendingPathComponent(name), configuration: cfg)
        }
        let spans = try Self.spans(in: models, prefix: "dec_", suffix: ".mlmodelc")
        self.load = { f in try spans.enumerated().map { i, s in
            let t0 = Date(); let m = try load(s, f)
            Self.trace?("load \(s) \(f) \(Int(Date().timeIntervalSince(t0) * 1000)) ms")
            loaded(Double(i + 1) / Double(spans.count))
            return m
        } }
        self.mode = mode
        let pre = try self.load("prefill")
        let ins = pre[0].modelDescription.inputDescriptionsByName
        let dec = mode == .prefillOnly ? nil : try self.load("decode")
        for (i, m) in (dec ?? pre).enumerated() {
            let outs = m.modelDescription.outputDescriptionsByName
            guard (outs["logits"] != nil || outs["tokens"] != nil) == (i == spans.count - 1) else {
                throw Self.fail("only the last chunk may output logits or tokens (\(spans[i]))")
            }
        }
        maxLen = ins["attention_mask"]!.multiArrayConstraint!.shape.last!.intValue
        q = ins["hidden_states"]!.multiArrayConstraint!.shape[1].intValue
        hidden = ins["hidden_states"]!.multiArrayConstraint!.shape[2].intValue
        self.theta = theta
        let (rc, rs) = Self.makeRopeTable(maxLen: maxLen, headDim: Self.headDim, theta: theta)
        ropeCos = rc
        ropeSin = rs
        self.dec = dec
        self.pre = pre
    }

    static func makeRopeTable(maxLen: Int, headDim hd: Int, theta: Double) -> (cos: [Float16], sin: [Float16]) {
        let half = hd / 2
        var rc = [Float16](repeating: 0, count: maxLen * hd)
        var rs = [Float16](repeating: 0, count: maxLen * hd)
        let inv = (0..<half).map { 1 / pow(theta, Double(2 * $0) / Double(hd)) }
        for pos in 0..<maxLen {
            let base = pos * hd
            for d in 0..<half {
                let a = Double(pos) * inv[d]
                let c = Float16(cos(a)), s = Float16(sin(a))
                rc[base + d] = c; rc[base + d + half] = c
                rs[base + d] = s; rs[base + d + half] = s
            }
        }
        return (rc, rs)
    }

    /// The chunk files `<prefix><a>-<b><suffix>` in layer order; throws unless they start at layer 0 and join up, with b
    /// the first layer after the chunk, or its last one when `inclusive`.
    static func spans(in models: URL, prefix: String, suffix: String, inclusive: Bool = false) throws -> [String] {
        let spans = try FileManager.default.contentsOfDirectory(atPath: models.path)
            .filter { $0.hasPrefix(prefix) && $0.hasSuffix(suffix) }
            .map { n -> (Int, Int, String) in
                let ab = n.dropFirst(prefix.count).dropLast(suffix.count).split(separator: "-").compactMap { Int($0) }
                guard ab.count == 2, case let end = inclusive ? ab[1] + 1 : ab[1], ab[0] < end else { throw fail("bad chunk name \(n)") }
                return (ab[0], end, n)
            }.sorted { $0.0 < $1.0 }
        guard let first = spans.first, first.0 == 0 else { throw fail("no chunk starting at layer 0 in \(models.path)") }
        for (x, y) in zip(spans, spans.dropFirst()) where x.1 != y.0 {
            throw fail("chunks \(x.2) and \(y.2) leave a gap or overlap")
        }
        return spans.map(\.2)
    }

    /// Whether `verify` works: the prefill function's head outputs every row's greedy token.
    var canVerify: Bool {
        (try? models("prefill"))?.last?.modelDescription.outputDescriptionsByName["tokens"] != nil
    }

    /// The models of `function`, loading them when needed.
    private func models(_ function: String) throws -> [MLModel] {
        if let m = function == "prefill" ? pre : dec { return m }
        if failLoads > 0 { failLoads -= 1; throw Self.fail("injected load failure (\(function))") }
        let t0 = Date()
        let m = try load(function)
        Self.trace?("loaded \(function) in \(Int(Date().timeIntervalSince(t0) * 1000)) ms")
        if function == "prefill" { pre = m } else { dec = m }
        return m
    }

    static func fail(_ m: String) -> NSError { NSError(domain: "CoreMLDecoder", code: 1, userInfo: [NSLocalizedDescriptionKey: m]) }

    /// The six inputs of one call: q slots from position `start`, h holding the real rows and the rest padding.
    /// Rows of the mask and the rotary angles are written in blocks; `inputsAreTheRowByRowOnes` keeps them equal to
    /// the element-by-element version they replace (D1: that version cost 12-24 ms per 64-row call).
    static func inputs(_ h: ArraySlice<[Float16]>, start: Int, q: Int, hidden: Int, maxLen: Int, theta: Double,
                       ropeCos: [Float16]? = nil, ropeSin: [Float16]? = nil) throws
        -> (MLMultiArray, MLMultiArray, MLMultiArray, MLMultiArray, MLMultiArray, MLMultiArray) {
        let hd = headDim
        let hs = try f16([1, q, hidden]), cs = try f16([1, q, hd]), sn = try f16([1, q, hd])
        let am = try f16([1, 1, q, maxLen]), up = try f16([1, 1, maxLen, q]), sel = try f16([1, 1, q])
        let hp = hs.dataPointer.bindMemory(to: Float16.self, capacity: hs.count)
        let cp = cs.dataPointer.bindMemory(to: Float16.self, capacity: cs.count), sp = sn.dataPointer.bindMemory(to: Float16.self, capacity: sn.count)
        let ap = am.dataPointer.bindMemory(to: Float16.self, capacity: am.count), upp = up.dataPointer.bindMemory(to: Float16.self, capacity: up.count)
        if let ropeCos, let ropeSin {
            ropeCos.withUnsafeBufferPointer { rc in
                ropeSin.withUnsafeBufferPointer { rs in
                    for (j, row) in h.enumerated() {
                        let pos = start + j
                        row.withUnsafeBufferPointer { (hp + j * hidden).update(from: $0.baseAddress!, count: hidden) }
                        (cp + j * hd).update(from: rc.baseAddress! + pos * hd, count: hd)
                        (sp + j * hd).update(from: rs.baseAddress! + pos * hd, count: hd)
                        (ap + j * maxLen + pos + 1).update(repeating: -1e4, count: maxLen - pos - 1)  // 0...pos stay 0 (f16 zero-fills)
                        upp[pos * q + j] = 1
                    }
                }
            }
        } else {
            let inv = (0..<hd / 2).map { 1 / pow(theta, Double(2 * $0) / Double(hd)) }
            for (j, row) in h.enumerated() {
                let pos = start + j
                row.withUnsafeBufferPointer { (hp + j * hidden).update(from: $0.baseAddress!, count: hidden) }
                for d in 0..<hd / 2 {
                    let a = Double(pos) * inv[d], c = Float16(cos(a)), n = Float16(sin(a))
                    cp[j * hd + d] = c; cp[j * hd + d + hd / 2] = c; sp[j * hd + d] = n; sp[j * hd + d + hd / 2] = n
                }
                (ap + j * maxLen + pos + 1).update(repeating: -1e4, count: maxLen - pos - 1)  // 0...pos stay 0 (f16 zero-fills)
                upp[pos * q + j] = 1
            }
        }
        for j in h.count..<q { (ap + j * maxLen + 1).update(repeating: -1e4, count: maxLen - 1) }  // padding rows attend to slot 0
        sel.dataPointer.bindMemory(to: Float16.self, capacity: q)[h.count - 1] = 1
        return (hs, cs, sn, am, up, sel)
    }

    static func f16(_ shape: [Int]) throws -> MLMultiArray {
        let a = try MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: .float16)
        memset(a.dataPointer, 0, a.count * 2)
        return a
    }

    /// Fresh, all-zero KV. Stale positions need no clearing otherwise: attention only reads positions up to the
    /// current one, and each step overwrites the positions it writes.
    /// Installs `s` as the KV (nil: fresh on the next call) and returns the KV it replaces.
    /// Also safe after a failed load, when no function is loaded.
    func reset() { states = nil }

    func history(_ n: Int, filling: Bool, _ body: (UnsafeMutableRawBufferPointer) throws -> Void) throws -> Bool {
        let models = try models("prefill")
        if states == nil { states = models.map { $0.makeState() } }
        for (m, state) in zip(models, states!) {
            for name in m.modelDescription.stateDescriptionsByName.keys.sorted() {
                try state.withMultiArray(for: name) { a in  // (1, KV heads, positions, headDim)
                    let s = a.strides.map(\.intValue), row = s[2] * 2
                    guard a.dataType == .float16, a.shape.count == 4, a.shape[2].intValue == maxLen, s[3] == 1 else { throw Self.fail("unexpected \(name)") }
                    for h in 0..<a.shape[1].intValue { try body(.init(start: a.dataPointer + h * s[1] * 2, count: n * row)) }
                }
            }
        }
        return true
    }

    /// Writes `rows` at positions start..<start+rows.count in q-token prefill calls; returns the greedy next token.
    func prefill(_ rows: ArraySlice<[Float16]>, start: Int) throws -> Int {
        guard !rows.isEmpty, start + rows.count <= maxLen else { throw Self.fail("prefill of \(rows.count) at \(start) does not fit \(maxLen)") }
        var next = 0
        for s in stride(from: rows.startIndex, to: rows.endIndex, by: q) {
            let part = rows[s..<min(s + q, rows.endIndex)]
            next = try step(try models("prefill"), part, start: start + (s - rows.startIndex), q: q)
            Self.trace?("prefilled \(start + s - rows.startIndex + part.count)")
        }
        return next
    }

    /// Writes one row at `pos`; returns the greedy next token.
    func decode(_ row: [Float16], pos: Int) throws -> Int {
        guard pos < maxLen else { throw Self.fail("position \(pos) is past the \(maxLen)-position cache") }
        if pos % 16 == 0 { Self.trace?("decode at \(pos)") }
        if mode == .prefillOnly { return try step(try models("prefill"), [row][...], start: pos, q: q) }
        return try step(try models("decode"), [row][...], start: pos, q: 1)
    }

    /// Writes `rows` (at most q) at start..<start+rows.count in one call; returns the greedy token after each row.
    /// Needs a prefill head that outputs `tokens` (canVerify).
    func verify(_ rows: ArraySlice<[Float16]>, start: Int) throws -> [Int] {
        guard !rows.isEmpty, rows.count <= q, start + rows.count <= maxLen else {
            throw Self.fail("verify of \(rows.count) at \(start) does not fit q \(q) and \(maxLen) positions")
        }
        return try autoreleasepool { try stepInPool(try models("prefill"), rows, start: start, q: q, all: true) }
    }

    private func step(_ models: [MLModel], _ h: ArraySlice<[Float16]>, start: Int, q: Int) throws -> Int {
        // Core ML hands back autoreleased outputs; without a pool per call they pile up for a whole request.
        try autoreleasepool { try stepInPool(models, h, start: start, q: q, all: false).last! }
    }

    /// The greedy token after the last row of `h`, or with `all` after every row.
    private func stepInPool(_ models: [MLModel], _ h: ArraySlice<[Float16]>, start: Int, q: Int, all: Bool) throws -> [Int] {
        let (hs, cs, sn, am, up, sel) = try Self.inputs(h, start: start, q: q, hidden: hidden, maxLen: maxLen, theta: theta,
                                                        ropeCos: ropeCos, ropeSin: ropeSin)
        var feeds: [String: MLMultiArray] = ["hidden_states": hs, "position_cos": cs, "position_sin": sn, "attention_mask": am, "update_mask": up]
        var out: MLFeatureProvider?
        if states == nil { states = models.map { $0.makeState() } }
        for (i, (m, st)) in zip(models, states!).enumerated() {
            if i == models.count - 1 && m.modelDescription.inputDescriptionsByName["select"] != nil { feeds["select"] = sel }
            out = try m.prediction(from: MLDictionaryFeatureProvider(dictionary: feeds), using: st)
            if let next = out!.featureValue(for: "hidden")?.multiArrayValue { feeds["hidden_states"] = next }
        }
        lastLogits = out!.featureValue(for: "logits")?.multiArrayValue
        if let t = out!.featureValue(for: "tokens")?.multiArrayValue {
            let tp = t.dataPointer.bindMemory(to: Int32.self, capacity: t.count)
            return all ? (0..<h.count).map { Int(tp[$0]) } : [Int(tp[h.count - 1])]
        }
        guard !all else { throw Self.fail("this head outputs one row's logits, not every row's token") }
        let logits = out!.featureValue(for: "logits")!.multiArrayValue!
        let lp = logits.dataPointer.bindMemory(to: Float16.self, capacity: logits.count)
        return [Self.argmax(lp, logits.count, scratch: &argmaxScratch)]
    }

    /// RES-01: the index of the largest value (the first on ties). A scalar Float16 loop over the 151,936-entry vocabulary
    /// took about 9 ms per decode call, 37% of the ASR's decode time; widening to Float and vDSP takes well under 1 ms.
    static func argmax(_ p: UnsafePointer<Float16>, _ n: Int) -> Int {
        var scratch = [Float](repeating: 0, count: n)
        return argmax(p, n, scratch: &scratch)
    }

    /// Instance-buffer variant avoiding per-step heap allocation of the 608 KB float scratch array.
    static func argmax(_ p: UnsafePointer<Float16>, _ n: Int, scratch: inout [Float]) -> Int {
        if scratch.count < n {
            scratch = [Float](repeating: 0, count: n)
        }
        var value: Float = 0, index: vDSP_Length = 0
        scratch.withUnsafeMutableBufferPointer { o in
            var src = vImage_Buffer(data: UnsafeMutableRawPointer(mutating: p), height: 1, width: vImagePixelCount(n), rowBytes: n * 2)
            var dst = vImage_Buffer(data: o.baseAddress!, height: 1, width: vImagePixelCount(n), rowBytes: n * 4)
            vImageConvert_Planar16FtoPlanarF(&src, &dst, 0)
            vDSP_maxvi(o.baseAddress!, 1, &value, &index, vDSP_Length(n))
        }
        return Int(index)
    }
}
