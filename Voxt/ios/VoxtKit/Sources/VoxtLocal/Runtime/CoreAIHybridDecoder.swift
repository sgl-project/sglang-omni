#if canImport(CoreAI)
import CoreAI
import Foundation

// Qwen3.5-0.8B on Core AI (iOS 27): luokelabs/Qwen3.5-0.8B-Base-CoreAI-ANE, unchanged. Three of its four layers keep a
// running state (rec, conv) in place of a KV, and that state cannot step back over a rejected draft. So a call commits
// only the rows known to be right; the drafts after them wait in `tried`, and the next call commits those its start
// position accepts. Directory:
//   chunk_L<a>-<b>.aimodel  functions t<T>: a chain of up to T rows, the first ones committed; p<T>: up to T committed rows
//   head.aimodel            functions t<T>: x -> logits (T, vocab)
@available(iOS 27.0, macOS 27.0, *)
final class CoreAIHybridDecoder: CleanDecoder {
    let maxLen: Int, hidden: Int
    let q = 8  // a longer chain in one t<T> call loses float16 precision
    let canVerify = true
    private typealias Buffer = CoreAIDecoder.Buffer
    private let theta = 10_000_000.0
    private let mask: Buffer
    private let kv: [Buffer], rec: [Buffer], conv: [Buffer]
    private var chains: [Int: Entry] = [:]
    private let bulk: Entry, bulkRows: Int
    private let last: (x: Buffer, logits: Buffer, step: CoreAIDecoder.Step)  // the head on the one row a bulk call needs

    private var rows: [[Float16]] = []  // committed, kept to run again after a step back
    private var tried: [[Float16]] = []  // the last call's rows after the committed ones
    private var saved: (pos: Int, state: [Data])?  // where the last step back went: the end of the fixed prompt

    private struct Entry {
        let io: [String: Buffer], y: Buffer
        let kv: [Buffer], rec: [Buffer], conv: [Buffer]
        let steps: [CoreAIDecoder.Step]
    }

    init(models: URL, loaded: (Double) -> Void = { _ in }) throws {
        let names = try CoreMLDecoder.spans(in: models, prefix: "chunk_L", suffix: ".aimodel", inclusive: true)
        let chunks = try names.enumerated().map { i, name in
            defer { loaded(Double(i + 1) / Double(names.count + 1)) }
            return try CoreAIDecoder.load(models.appendingPathComponent(name))
        }
        let head = try CoreAIDecoder.load(models.appendingPathComponent("head.aimodel"))
        loaded(1)
        func sizes(_ p: String) -> [Int] { chunks[0].keys.compactMap { $0.hasPrefix(p) ? Int($0.dropFirst()) : nil }.sorted() }
        let small = sizes("t").filter { $0 <= 8 }
        guard small.last == 8, let least = small.first, let big = sizes("p").last else {
            throw CoreMLDecoder.fail("no usable call size in \(models.lastPathComponent)")
        }
        func function(_ c: [String: InferenceFunction], _ n: String) throws -> InferenceFunction {
            guard let f = c[n] else { throw CoreMLDecoder.fail("a package lacks \(n)") }
            return f
        }
        func inputs(_ f: InferenceFunction, _ p: String) -> [String] { f.descriptor.inputNames.filter { $0.hasPrefix(p) && Int($0.dropFirst(p.count)) != nil } }
        let mask = try Buffer(function(chunks[0], "t\(least)"), "mask")
        var kv: [Buffer] = [], rec: [Buffer] = [], conv: [Buffer] = []
        for c in chunks {
            let f = try function(c, "t\(least)")
            kv += try f.descriptor.inputNames.filter(CoreAIDecoder.isKV).map { try Buffer(f, $0) }
            rec += try inputs(f, "rec").map { try Buffer(f, $0) }
            conv += try inputs(f, "conv").map { try Buffer(f, $0) }
        }
        func entry(_ name: String, _ own: [String], conv convOut: String) throws -> Entry {
            let fs = try chunks.map { try function($0, name) }
            let io = try Dictionary(uniqueKeysWithValues: own.map { ($0, try Buffer(fs[0], $0)) })
            var y = io["x"]!, steps: [CoreAIDecoder.Step] = [], kvNew: [Buffer] = [], recNew: [Buffer] = [], convNew: [Buffer] = []
            for f in fs {
                let k = f.descriptor.inputNames.filter(CoreAIDecoder.isKV), r = inputs(f, "rec"), c = inputs(f, "conv")
                let k2 = try k.map { try Buffer(f, $0 + "_new", output: true) }
                let r2 = try r.map { try Buffer(f, "rec_out" + $0.dropFirst(3), output: true) }
                let c2 = try c.map { try Buffer(f, convOut + $0.dropFirst(4), output: true) }
                let out = try Buffer(f, "y", output: true)
                let shared = own.filter { $0 != "x" }.map { ($0, io[$0]!) }
                steps.append(.init(function: f,
                                   inputs: [("x", y), ("mask", mask)] + shared + zip(k, kv[kvNew.count...]) + zip(r, rec[recNew.count...])
                                       + zip(c, conv[convNew.count...]),
                                   outputs: [("y", out)] + zip(k.map { $0 + "_new" }, k2) + zip(r.map { "rec_out" + $0.dropFirst(3) }, r2)
                                       + zip(c.map { convOut + $0.dropFirst(4) }, c2)))
                kvNew += k2; recNew += r2; convNew += c2; y = out
            }
            guard zip(rec, recNew).allSatisfy({ $0.strides == $1.strides && $0.shape == $1.shape }) else { throw CoreMLDecoder.fail("the running state changes layout") }
            return Entry(io: io, y: y, kv: kvNew, rec: recNew, conv: convNew, steps: steps)
        }
        for t in small {
            let e = try entry("t\(t)", ["x", "cos", "sin", "anc", "tsel", "cmask", "clast"], conv: "rows")
            // Row i follows row i - 1: it sees rows 0...i, and its three previous rows start in the kept ones.
            let anc = e.io["anc"]!, tsel = e.io["tsel"]!
            for i in 0..<t {
                for j in 0...i { anc.p[i * anc.strides[0] + j] = 1 }
                for k in 1...3 { tsel.p[(k - 1) * tsel.strides[0] + i * tsel.strides[1] + 3 + i - k] = 1 }
            }
            let f = try function(head, "t\(t)"), l = try Buffer(f, "logits", output: true)
            chains[t] = Entry(io: e.io, y: l, kv: e.kv, rec: e.rec, conv: e.conv, steps: e.steps + [try Self.headStep(f, e.y, l)])
        }
        bulk = try entry("p\(big)", ["x", "cos", "sin", "valid", "sel_out"], conv: "conv_new")
        bulkRows = big
        let f = try function(head, "t\(least)"), x = try Buffer(f, "x"), l = try Buffer(f, "logits", output: true)
        last = (x, l, try Self.headStep(f, x, l))
        (self.mask, self.kv, self.rec, self.conv) = (mask, kv, rec, conv)
        maxLen = mask.shape[1]
        hidden = x.shape[1]
    }

    /// The head also returns each row's scale (pm, ps), which greedy decoding does not read.
    private static func headStep(_ f: InferenceFunction, _ x: Buffer, _ logits: Buffer) throws -> CoreAIDecoder.Step {
        .init(function: f, inputs: [("x", x)], outputs: [("logits", logits)] + (try ["pm", "ps"].map { ($0, try Buffer(f, $0, output: true)) }))
    }

    func reset() { stepBack(to: nil); rows = []; tried = []; saved = nil }

    func room(at start: Int) -> Int { start > rows.count ? max(1, q - (start - rows.count)) : q }

    func prefill(_ new: ArraySlice<[Float16]>, start: Int) throws -> Int {
        guard !new.isEmpty, start + new.count <= maxLen else { throw CoreMLDecoder.fail("prefill of \(new.count) at \(start) does not fit \(maxLen)") }
        try seek(start)
        return try commit(tried + new)
    }

    func decode(_ row: [Float16], pos: Int) throws -> Int { try verify([row][...], start: pos)[0] }

    func verify(_ new: ArraySlice<[Float16]>, start: Int) throws -> [Int] {
        guard !new.isEmpty, new.count <= q, start + new.count <= maxLen else {
            throw CoreMLDecoder.fail("verify of \(new.count) at \(start) does not fit q \(q) and \(maxLen) positions")
        }
        try seek(start)
        if tried.count + new.count > q { _ = try commit(tried) }
        let known = tried.count
        return Array(try chain(tried + new, commit: known + 1)[known...])
    }

    /// Makes `start` the next position: keeps the tried rows before it, or steps back and runs the rows up to it again.
    /// That happens once per fixed prompt; the state there is kept, so the next step back to it runs nothing.
    private func seek(_ start: Int) throws {
        if start >= rows.count {
            guard start - rows.count <= tried.count else { throw CoreMLDecoder.fail("position \(start) is past the \(rows.count + tried.count) rows read") }
            tried.removeSubrange((start - rows.count)...)
            return
        }
        if let s = saved, s.pos > start { saved = nil }
        let again = Array(rows[(saved?.pos ?? 0)..<start])
        stepBack(to: saved?.state)
        rows.removeSubrange((saved?.pos ?? 0)...)
        tried = []
        if !again.isEmpty { _ = try commit(again) }
        if start > 0, saved?.pos != start { saved = (start, (rec + conv).map { Data(bytes: $0.surface.baseAddress, count: $0.surface.allocationSize) }) }
    }

    private func stepBack(to state: [Data]?) {
        for (i, b) in (rec + conv).enumerated() {
            if let state { state[i].withUnsafeBytes { b.surface.baseAddress.copyMemory(from: $0.baseAddress!, byteCount: $0.count) } } else { b.clear() }
        }
    }

    /// Commits all of `new`; the token after the last one.
    private func commit(_ new: [[Float16]]) throws -> Int {
        var at = 0, next = 0
        while at < new.count {
            let left = new.count - at, n = min(left, left > q ? bulkRows : q), part = Array(new[at..<at + n])
            next = n > q ? try bulkCall(part, answer: n == left) : try chain(part, commit: n).last!
            at += n
        }
        tried = []
        return next
    }

    private func bulkCall(_ new: [[Float16]], answer: Bool) throws -> Int {
        let n = new.count, valid = bulk.io["valid"]!, sel = bulk.io["sel_out"]!
        fill(bulk, new)
        valid.clear(); sel.clear()
        for i in 0..<n { valid.p[i * valid.strides[1]] = 1 }
        for i in 0..<3 { sel.p[i * sel.strides[0] + n + i] = 1 }
        try run(bulk.steps)
        keep(bulk, new, convFrom: 0)
        guard answer else { return 0 }
        last.x.clear()
        for c in 0..<hidden { last.x.p[c * last.x.strides[1]] = bulk.y.p[c * bulk.y.strides[1] + n - 1] }
        try run([last.step])
        return CoreMLDecoder.argmax(last.logits.p, last.logits.shape[1])
    }

    /// One call over at most q rows, the first `n` committed; the token after each row.
    private func chain(_ new: [[Float16]], commit n: Int) throws -> [Int] {
        let e = chains[chains.keys.filter { $0 >= new.count }.min()!]!, cmask = e.io["cmask"]!, clast = e.io["clast"]!
        fill(e, new)
        cmask.clear(); clast.clear()
        for i in 0..<n { cmask.p[i * cmask.strides[1]] = 1 }
        clast.p[(n - 1) * clast.strides[1]] = 1
        try run(e.steps)
        keep(e, Array(new[..<n]), convFrom: n)
        tried = Array(new[n...])
        return new.indices.map { CoreMLDecoder.argmax(e.y.p + $0 * e.y.strides[0], e.y.shape[1]) }
    }

    private func run(_ steps: [CoreAIDecoder.Step]) throws {
        try CoreAIDecoder.blocking { for s in steps { try await s.run() } }
    }

    private func fill(_ e: Entry, _ new: [[Float16]]) {
        let x = e.io["x"]!, cos = e.io["cos"]!, sin = e.io["sin"]!, dim = cos.shape[1], start = rows.count
        x.clear()
        for (j, row) in new.enumerated() { for c in 0..<hidden { x.p[c * x.strides[1] + j] = row[c] } }
        for j in 0..<cos.shape[0] {
            for d in 0..<dim / 2 {
                let a = Double(start + j) / pow(theta, Double(2 * d) / Double(dim)), at = j * cos.strides[0] + d
                let c = Float16(Foundation.cos(a)), s = Float16(Foundation.sin(a))
                cos.p[at] = c; cos.p[at + dim / 2] = c; sin.p[at] = s; sin.p[at + dim / 2] = s
            }
        }
        mask.p.update(repeating: 0, count: start)
        (mask.p + start).update(repeating: -1e4, count: maxLen - start)
    }

    /// Takes a call's new state. `convFrom` is where the last three rows start in its conv output.
    private func keep(_ e: Entry, _ new: [[Float16]], convFrom: Int) {
        for (to, from) in zip(rec, e.rec) { to.surface.baseAddress.copyMemory(from: from.surface.baseAddress, byteCount: min(to.surface.allocationSize, from.surface.allocationSize)) }
        for (to, from) in zip(conv, e.conv) {
            for i in 0..<3 { (to.p + i * to.strides[0]).update(from: from.p + (convFrom + i) * from.strides[0], count: to.shape[1]) }
        }
        for (to, from) in zip(kv, e.kv) {
            for h in 0..<to.shape[0] {
                (to.p + h * to.strides[0] + rows.count * to.strides[1]).update(from: from.p + h * from.strides[0], count: new.count * to.strides[1])
            }
        }
        rows += new
    }
}
#endif
