import Accelerate
import CoreML
import Foundation

// A Qwen3 text decoder on Core ML, split into layer chunks (convert_decoder.py + merge.py, compiled to .mlmodelc):
//   dec_<a>-<b>.mlmodelc   layers a..<b with functions `prefill` (q tokens) and `decode` (1 token); the chunk that ends
//                          the stack also has the final norm and lm_head and outputs `logits` (of the `select`ed row)
//                          or `tokens` (the greedy token of every row, x4b_argmax.sh), the others `hidden`.
// The KV cache lives in one MLState per chunk. Shared by Qwen3-ASR (QwenASR) and the cleanup model (CoreMLClean).
// Each loaded function holds its own copy of the weights, so on iPhone the 4B cannot hold both (about 7 GB, the app
// limit is 6.4 GB). `.swap` keeps one at a time and reloads the other from the Core ML cache when needed;
// `.prefillOnly` never loads `decode` and runs single tokens through the q-token function, padded.
final class CoreMLDecoder {
    static let headDim = 128
    nonisolated(unsafe) static var trace: ((String) -> Void)?
    private var pre: [MLModel]?, dec: [MLModel]?
    private let load: (String) throws -> [MLModel]
    enum Load { case both, swap, prefillOnly }
    let mode: Load
    let maxLen: Int  // KV positions, from the attention_mask input
    let q: Int  // tokens per prefill call
    let hidden: Int
    let theta: Double
    let name: String  // the model folder, to tell the ASR's calls from the cleanup model's
    private var states: [MLState]?  // nil: make fresh ones from whichever function runs next
    var failLoads = 0  // tests: make the next n model loads throw
    /// D1 (experimental, empty = off): row counts of extra `q<n>` functions (d1_chain.sh) that verify may run on
    /// instead of the full prefill graph. Loaded on first use, with `.both` only; a size that fails to load is dropped.
    var verifySizes: [Int] = []
    private var small: [Int: [MLModel]] = [:]
    /// D1: one entry per model call while non-nil. `asked` is the caller's operation (prefill, decode, verify),
    /// `function` the Core ML function that ran, `rows` the graph's physical rows, `valid` the rows that carried tokens.
    struct Call: Equatable { let model: String, asked: String, function: String, rows: Int, valid: Int, kv: Int, ms: Double; var prepMs = 0.0, predictMs = 0.0 }
    nonisolated(unsafe) static var calls: [Call]?
    /// The logits of the last call, when its head outputs them (nil after a `tokens` head). C6 reads the comma's.
    private(set) var lastLogits: MLMultiArray?

    init(models: URL, theta: Double, units: MLComputeUnits = .cpuAndNeuralEngine, mode: Load = .both) throws {
        func load(_ name: String, _ function: String) throws -> MLModel {
            let cfg = MLModelConfiguration()
            cfg.computeUnits = units
            cfg.functionName = function
            return try MLModel(contentsOf: models.appendingPathComponent(name), configuration: cfg)
        }
        let names = try FileManager.default.contentsOfDirectory(atPath: models.path)
            .filter { $0.hasPrefix("dec_") && $0.hasSuffix(".mlmodelc") }
        let spans = try names.map { n -> (Int, Int, String) in
            let ab = n.dropFirst(4).dropLast(9).split(separator: "-").compactMap { Int($0) }
            guard ab.count == 2, ab[0] < ab[1] else { throw Self.fail("bad chunk name \(n)") }
            return (ab[0], ab[1], n)
        }.sorted { $0.0 < $1.0 }
        guard let first = spans.first, first.0 == 0 else { throw Self.fail("no chunk starting at layer 0 in \(models.path)") }
        for (x, y) in zip(spans, spans.dropFirst()) where x.1 != y.0 {
            throw Self.fail("chunks \(x.2) and \(y.2) leave a gap or overlap")
        }
        self.load = { f in try spans.map { s in
            let t0 = Date(); let m = try load(s.2, f)
            Self.trace?("load \(s.2) \(f) \(Int(Date().timeIntervalSince(t0) * 1000)) ms")
            return m
        } }
        self.mode = mode
        var pre: [MLModel]? = try self.load("prefill")
        let ins = pre![0].modelDescription.inputDescriptionsByName
        if mode == .swap { pre = nil }  // never hold both functions, not even while loading
        let dec = mode == .prefillOnly ? nil : try self.load("decode")
        for (i, m) in (dec ?? pre!).enumerated() {
            let outs = m.modelDescription.outputDescriptionsByName
            guard (outs["logits"] != nil || outs["tokens"] != nil) == (i == spans.count - 1) else {
                throw Self.fail("only the last chunk may output logits or tokens (\(spans[i].2))")
            }
        }
        maxLen = ins["attention_mask"]!.multiArrayConstraint!.shape.last!.intValue
        q = ins["hidden_states"]!.multiArrayConstraint!.shape[1].intValue
        hidden = ins["hidden_states"]!.multiArrayConstraint!.shape[2].intValue
        self.theta = theta
        name = models.lastPathComponent
        self.dec = dec
        self.pre = pre
    }

    /// Whether `verify` works: the prefill function's head outputs every row's greedy token.
    var canVerify: Bool {
        (try? models("prefill"))?.last?.modelDescription.outputDescriptionsByName["tokens"] != nil
    }

    /// The models of `function`, loading them (and with swap, dropping the other function first) when needed.
    private func models(_ function: String) throws -> [MLModel] {
        if let m = function == "prefill" ? pre : dec { return m }
        if mode == .swap { pre = nil; dec = nil }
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
    static func inputs(_ h: ArraySlice<[Float16]>, start: Int, q: Int, hidden: Int, maxLen: Int, theta: Double) throws
        -> (MLMultiArray, MLMultiArray, MLMultiArray, MLMultiArray, MLMultiArray, MLMultiArray) {
        let hd = headDim
        let hs = try f16([1, q, hidden]), cs = try f16([1, q, hd]), sn = try f16([1, q, hd])
        let am = try f16([1, 1, q, maxLen]), up = try f16([1, 1, maxLen, q]), sel = try f16([1, 1, q])
        let hp = hs.dataPointer.bindMemory(to: Float16.self, capacity: hs.count)
        let cp = cs.dataPointer.bindMemory(to: Float16.self, capacity: cs.count), sp = sn.dataPointer.bindMemory(to: Float16.self, capacity: sn.count)
        let ap = am.dataPointer.bindMemory(to: Float16.self, capacity: am.count), upp = up.dataPointer.bindMemory(to: Float16.self, capacity: up.count)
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
    func exchange(_ s: [MLState]?) -> [MLState]? { defer { states = s }; return states }

    /// Also safe after a failed load, when no function is loaded.
    func reset() { states = nil }

    /// Writes `rows` at positions start..<start+rows.count in q-token prefill calls; returns the greedy next token.
    func prefill(_ rows: ArraySlice<[Float16]>, start: Int) throws -> Int {
        guard !rows.isEmpty, start + rows.count <= maxLen else { throw Self.fail("prefill of \(rows.count) at \(start) does not fit \(maxLen)") }
        var next = 0
        for s in stride(from: rows.startIndex, to: rows.endIndex, by: q) {
            let part = rows[s..<min(s + q, rows.endIndex)]
            next = try step(try models("prefill"), part, start: start + (s - rows.startIndex), q: q, asked: "prefill", function: "prefill")
            Self.trace?("prefilled \(start + s - rows.startIndex + part.count)")
        }
        return next
    }

    /// Writes one row at `pos`; returns the greedy next token.
    func decode(_ row: [Float16], pos: Int) throws -> Int {
        guard pos < maxLen else { throw Self.fail("position \(pos) is past the \(maxLen)-position cache") }
        if pos % 16 == 0 { Self.trace?("decode at \(pos)") }
        if mode == .prefillOnly { return try step(try models("prefill"), [row][...], start: pos, q: q, asked: "decode", function: "prefill") }
        return try step(try models("decode"), [row][...], start: pos, q: 1, asked: "decode", function: "decode")
    }

    /// Writes `rows` (at most q) at start..<start+rows.count in one call; returns the greedy token after each row.
    /// Needs a prefill head that outputs `tokens` (canVerify).
    func verify(_ rows: ArraySlice<[Float16]>, start: Int) throws -> [Int] {
        guard !rows.isEmpty, rows.count <= q, start + rows.count <= maxLen else {
            throw Self.fail("verify of \(rows.count) at \(start) does not fit q \(q) and \(maxLen) positions")
        }
        let g = mode == .both ? Self.graph(rows: rows.count, sizes: verifySizes, q: q) : q
        if g < q {
            do {
                let m = try small[g] ?? load("q\(g)")
                small[g] = m
                return try autoreleasepool { try stepInPool(m, rows, start: start, q: g, all: true, asked: "verify", function: "q\(g)") }
            } catch where small[g] == nil {
                verifySizes.removeAll { $0 == g }
                Self.trace?("q\(g) unavailable: \(error)")
            }
        }
        return try autoreleasepool { try stepInPool(try models("prefill"), rows, start: start, q: q, all: true, asked: "verify", function: "prefill") }
    }

    /// Loads the `verifySizes` functions now, so the first request does not wait for them (D1: loading them inside
    /// the request cost more than they saved). A size that fails to load is dropped. Returns the sizes kept.
    @discardableResult func preloadVerifySizes() -> [Int] {
        guard mode == .both else { verifySizes = []; return [] }
        for g in verifySizes where small[g] == nil {
            do { small[g] = try load("q\(g)") } catch {
                verifySizes.removeAll { $0 == g }
                Self.trace?("q\(g) unavailable: \(error)")
            }
        }
        return verifySizes
    }

    /// The smallest graph that holds `rows`: one of `sizes` below q, else q.
    static func graph(rows: Int, sizes: [Int], q: Int) -> Int {
        sizes.filter { $0 >= rows && $0 < q }.min() ?? q
    }

    private func step(_ models: [MLModel], _ h: ArraySlice<[Float16]>, start: Int, q: Int, asked: String, function: String) throws -> Int {
        // Core ML hands back autoreleased outputs; without a pool per call they pile up for a whole request.
        try autoreleasepool { try stepInPool(models, h, start: start, q: q, all: false, asked: asked, function: function).last! }
    }

    /// The greedy token after the last row of `h`, or with `all` after every row.
    /// Seconds spent building inputs, in each model's prediction, and reading the answer, summed over calls (profiling).
    static var prof = (prep: 0.0, predict: [Double](), read: 0.0, calls: 0)
    nonisolated(unsafe) static var makeStateS = 0.0  // J1: time spent making fresh KV states
    private func stepInPool(_ models: [MLModel], _ h: ArraySlice<[Float16]>, start: Int, q: Int, all: Bool, asked: String, function: String) throws -> [Int] {
        let p0 = DispatchTime.now().uptimeNanoseconds
        var prepNs: UInt64 = 0, predictNs: UInt64 = 0
        defer {
            if Self.calls != nil {
                Self.calls!.append(Call(model: name, asked: asked, function: function, rows: q, valid: h.count, kv: start,
                                        ms: Double(DispatchTime.now().uptimeNanoseconds - p0) / 1e6,
                                        prepMs: Double(prepNs) / 1e6, predictMs: Double(predictNs) / 1e6))
            }
        }
        let (hs, cs, sn, am, up, sel) = try Self.inputs(h, start: start, q: q, hidden: hidden, maxLen: maxLen, theta: theta)
        var feeds: [String: MLMultiArray] = ["hidden_states": hs, "position_cos": cs, "position_sin": sn, "attention_mask": am, "update_mask": up]
        var out: MLFeatureProvider?
        var p1 = DispatchTime.now().uptimeNanoseconds
        Self.prof.prep += Double(p1 - p0) / 1e9; Self.prof.calls += 1
        prepNs = p1 - p0
        if Self.prof.predict.count < models.count { Self.prof.predict = Array(repeating: 0, count: models.count) }
        if states == nil {
            let t = DispatchTime.now().uptimeNanoseconds
            states = models.map { $0.makeState() }
            Self.makeStateS += Double(DispatchTime.now().uptimeNanoseconds - t) / 1e9
        }
        for (i, (m, st)) in zip(models, states!).enumerated() {
            if i == models.count - 1 && m.modelDescription.inputDescriptionsByName["select"] != nil { feeds["select"] = sel }
            out = try m.prediction(from: MLDictionaryFeatureProvider(dictionary: feeds), using: st)
            if let next = out!.featureValue(for: "hidden")?.multiArrayValue { feeds["hidden_states"] = next }
            let p2 = DispatchTime.now().uptimeNanoseconds; Self.prof.predict[i] += Double(p2 - p1) / 1e9; predictNs += p2 - p1; p1 = p2
        }
        defer { Self.prof.read += Double(DispatchTime.now().uptimeNanoseconds - p1) / 1e9 }
        lastLogits = out!.featureValue(for: "logits")?.multiArrayValue
        if let t = out!.featureValue(for: "tokens")?.multiArrayValue {
            let tp = t.dataPointer.bindMemory(to: Int32.self, capacity: t.count)
            return all ? (0..<h.count).map { Int(tp[$0]) } : [Int(tp[h.count - 1])]
        }
        guard !all else { throw Self.fail("this head outputs one row's logits, not every row's token") }
        let logits = out!.featureValue(for: "logits")!.multiArrayValue!
        let lp = logits.dataPointer.bindMemory(to: Float16.self, capacity: logits.count)
        return [Self.argmax(lp, logits.count)]
    }

    /// RES-01: the index of the largest value (the first on ties). A scalar Float16 loop over the 151,936-entry vocabulary
    /// took about 9 ms per decode call, 37% of the ASR's decode time; widening to Float and vDSP takes well under 1 ms.
    static func argmax(_ p: UnsafePointer<Float16>, _ n: Int) -> Int {
        var f = [Float](repeating: 0, count: n)
        f.withUnsafeMutableBufferPointer { o in
            var src = vImage_Buffer(data: UnsafeMutableRawPointer(mutating: p), height: 1, width: vImagePixelCount(n), rowBytes: n * 2)
            var dst = vImage_Buffer(data: o.baseAddress!, height: 1, width: vImagePixelCount(n), rowBytes: n * 4)
            vImageConvert_Planar16FtoPlanarF(&src, &dst, 0)
        }
        var value: Float = 0, index: vDSP_Length = 0
        vDSP_maxvi(f, 1, &value, &index, vDSP_Length(n))
        return Int(index)
    }
}
