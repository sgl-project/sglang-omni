import Accelerate
import CoreML
import Foundation

// Qwen3-ASR-0.6B on Core ML: 16 kHz mono samples in, text out.
// Models (from convert_encoder.py / convert_decoder.py + merge.py, compiled to .mlmodelc):
//   enc.mlmodelc            one 8 s window: mel [1,128,800] -> audio_embeds [1,104,1024]
//   dec_<a>-<b>.mlmodelc    layers a..<b, functions `prefill` (64 tokens) and `decode` (1 token); the last one
//                           also has the final norm and lm_head (0.6B: 0-14, 14-28; 1.7B: 0-8, 8-16, 16-24, 24-28)
// Assets (export_assets.py): mel_filters.f32, embed.f16, vocab.bin, prompt.json.
final class QwenASR {
    static let nFFT = 400, hop = 160, nMel = 128, bins = 201
    static let winFrames = 800, winTokens = 104

    nonisolated(unsafe) static var trace: ((String) -> Void)?
    nonisolated(unsafe) static var draftK = 16  // ASR draft length when replaying an early transcript
    nonisolated(unsafe) static var decodeCap = Int.max  // tests only: stop before EOS to exercise the incomplete path
    /// M2 item 4: nil once let go after a take (switch releaseEncoder); the next encode loads it again. On the model queue.
    private var enc: MLModel?
    private let loadEncoder: () throws -> MLModel
    var encoderLoaded: Bool { enc != nil }
    func releaseEncoder() { enc = nil }
    let decoder: CoreMLDecoder
    let filters: [Float]  // [bins x nMel]
    let hidden: Int  // 1024 (0.6B) or 2048 (1.7B), read from the encoder's output
    let embed: Data  // [vocab x hidden] float16, memory-mapped
    let vocab: [Data]
    let prefix: [Int], suffix: [Int], eos: Set<Int>, asrText: Int
    // Periodic Hann window and a plain real DFT [nFFT x bins] (400 is not a size vDSP's FFT takes).
    private static let window: [Float] = (0..<nFFT).map { 0.5 - 0.5 * cos(2 * Float.pi * Float($0) / Float(nFFT)) }
    private static let (cosT, sinT): ([Float], [Float]) = {
        var c = [Float](repeating: 0, count: nFFT * bins), s = c
        for n in 0..<nFFT { for k in 0..<bins {
            let a = 2 * Double.pi * Double(n * k % nFFT) / Double(nFFT)
            c[n * bins + k] = Float(cos(a)); s[n * bins + k] = Float(-sin(a))
        } }
        return (c, s)
    }()

    init(models: URL, assets: URL, units: MLComputeUnits = .cpuAndNeuralEngine, mode: CoreMLDecoder.Load = .both) throws {
        func load(_ name: String, _ function: String? = nil) throws -> MLModel {
            let cfg = MLModelConfiguration()
            cfg.computeUnits = units
            if let function { cfg.functionName = function }
            return try MLModel(contentsOf: models.appendingPathComponent(name), configuration: cfg)
        }
        let t0 = Date()
        loadEncoder = { try load("enc.mlmodelc") }
        let enc = try loadEncoder()
        self.enc = enc
        CoreMLDecoder.trace?("load enc.mlmodelc main \(Int(Date().timeIntervalSince(t0) * 1000)) ms")  // MEM-02
        decoder = try CoreMLDecoder(models: models, theta: 1_000_000, units: units, mode: mode)  // ENG-013: .prefillOnly skips loading decode
        hidden = enc.modelDescription.outputDescriptionsByName["audio_embeds"]!.multiArrayConstraint!.shape.last!.intValue
        let f = try Data(contentsOf: assets.appendingPathComponent("mel_filters.f32"))
        filters = f.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        embed = try Data(contentsOf: assets.appendingPathComponent("embed.f16"), options: .alwaysMapped)
        let v = try Data(contentsOf: assets.appendingPathComponent("vocab.bin"))
        vocab = v.withUnsafeBytes { raw in
            let u = raw.bindMemory(to: UInt32.self)
            let n = Int(u[0]), base = 4 * (n + 2)
            return (0..<n).map { i in v.subdata(in: (base + Int(u[1 + i]))..<(base + Int(u[2 + i]))) }
        }
        let p = try JSONSerialization.jsonObject(with: Data(contentsOf: assets.appendingPathComponent("prompt.json"))) as! [String: Any]
        prefix = p["prefix"] as! [Int]; suffix = p["suffix"] as! [Int]
        eos = Set(p["eos"] as! [Int]); asrText = p["asr_text"] as! Int
    }

    /// Whisper log-mel as Qwen3-ASR's processor computes it: [nMel x frames] row-major, frames = samples / 160.
    func mel(_ x: [Float]) -> (data: [Float], frames: Int) { Self.mel(x, filters: filters) }

    static func mel(_ x: [Float], filters: [Float]) -> (data: [Float], frames: Int) {
        let pad = Self.nFFT / 2, n = x.count
        // Reflect padding (torch.stft center=True).
        var padded = [Float](repeating: 0, count: n + 2 * pad)
        for i in 0..<pad { padded[pad - 1 - i] = x[min(i + 1, n - 1)]; padded[pad + n + i] = x[max(n - 2 - i, 0)] }
        padded.replaceSubrange(pad..<(pad + n), with: x)
        let frames = n / Self.hop  // stft gives 1 + n/hop frames; the processor drops the last one
        // RES-01: whole-array vDSP calls instead of element loops. The device builds are Debug (-Onone), where the loops
        // took 40-200 ms per call on a Mac; the values match to float rounding (melMatchesTheScalarOne).
        var fr = [Float](repeating: 0, count: frames * Self.nFFT)
        padded.withUnsafeBufferPointer { p in fr.withUnsafeMutableBufferPointer { f in
            for t in 0..<frames { vDSP_vmul(p.baseAddress! + t * Self.hop, 1, window, 1, f.baseAddress! + t * Self.nFFT, 1, vDSP_Length(Self.nFFT)) }
        } }
        var re = [Float](repeating: 0, count: frames * Self.bins), im = re
        vDSP_mmul(fr, 1, cosT, 1, &re, 1, vDSP_Length(frames), vDSP_Length(Self.bins), vDSP_Length(Self.nFFT))
        vDSP_mmul(fr, 1, sinT, 1, &im, 1, vDSP_Length(frames), vDSP_Length(Self.bins), vDSP_Length(Self.nFFT))
        var power = [Float](repeating: 0, count: frames * Self.bins)
        vDSP_vmma(re, 1, re, 1, im, 1, im, 1, &power, 1, vDSP_Length(power.count))  // re*re + im*im
        var m = [Float](repeating: 0, count: frames * Self.nMel)  // [frames x nMel]
        vDSP_mmul(power, 1, filters, 1, &m, 1, vDSP_Length(frames), vDSP_Length(Self.nMel), vDSP_Length(Self.bins))
        let len = vDSP_Length(m.count)
        var top: Float = -.infinity, floor: Float = 1e-10, four: Float = 4, quarter: Float = 0.25, count = Int32(m.count)
        m.withUnsafeMutableBufferPointer { b in
            let p = b.baseAddress!
            vDSP_vthr(p, 1, &floor, p, 1, len)
            vvlog10f(p, p, &count)
            vDSP_maxv(p, 1, &top, len)
            var low = top - 8
            vDSP_vthr(p, 1, &low, p, 1, len)
            vDSP_vsadd(p, 1, &four, p, 1, len)
            vDSP_vsmul(p, 1, &quarter, p, 1, len)  // exact: x / 4
        }
        var out = [Float](repeating: 0, count: frames * Self.nMel)
        vDSP_mtrans(m, 1, &out, 1, vDSP_Length(Self.nMel), vDSP_Length(frames))
        return (out, frames)
    }

    /// Audio tokens the encoder makes from `frames` mel frames (_get_feat_extract_output_lengths).
    static func tokens(_ frames: Int) -> Int {
        let leave = frames % 100
        guard leave > 0 else { return frames / 100 * 13 }
        let f = (leave - 1) / 2 + 1
        return ((f - 1) / 2 + 1 - 1) / 2 + 1 + frames / 100 * 13
    }

    static func f16(_ shape: [Int]) throws -> MLMultiArray { try CoreMLDecoder.f16(shape) }

    func encode(_ mel: [Float], frames: Int, fromWindow: Int = 0) throws -> [[Float16]] {
        let enc: MLModel
        if let e = self.enc { enc = e } else {
            let t0 = Date()
            enc = try loadEncoder()
            self.enc = enc
            CoreMLDecoder.trace?("load enc.mlmodelc again \(Int(Date().timeIntervalSince(t0) * 1000)) ms")  // M2 item 4
        }
        var rows: [[Float16]] = []
        var start = fromWindow * Self.winFrames
        while start < frames {
            let len = min(Self.winFrames, frames - start), n = Self.tokens(len)
            let m = try Self.f16([1, Self.nMel, Self.winFrames]), am = try Self.f16([1, 1, Self.winTokens, Self.winTokens])
            Self.window(mel, frames: frames, start: start, len: len, into: m.dataPointer)
            let ap = am.dataPointer.bindMemory(to: Float16.self, capacity: am.count)
            for r in 0..<Self.winTokens { for c in n..<Self.winTokens { ap[r * Self.winTokens + c] = -1e4 } }
            try autoreleasepool {
                let out = try enc.prediction(from: MLDictionaryFeatureProvider(dictionary: ["mel": m, "attention_mask": am]))
                let e = out.featureValue(for: "audio_embeds")!.multiArrayValue!
                let ep = e.dataPointer.bindMemory(to: Float16.self, capacity: e.count)
                for t in 0..<n { rows.append(Array(UnsafeBufferPointer(start: ep + t * hidden, count: hidden))) }
            }
            start += Self.winFrames
        }
        return rows
    }

    /// Mel frames start..<start+len of every band as Float16 into one encoder window [nMel x winFrames]. RES-01: one
    /// vImage call, the same rounding as Float16(x) per element (melWindowIsTheElementOne); the element loop cost about
    /// 7 ms per window in the Debug device builds.
    static func window(_ mel: [Float], frames: Int, start: Int, len: Int, into dst: UnsafeMutableRawPointer) {
        mel.withUnsafeBufferPointer { p in
            var src = vImage_Buffer(data: UnsafeMutableRawPointer(mutating: p.baseAddress! + start), height: vImagePixelCount(nMel),
                                    width: vImagePixelCount(len), rowBytes: frames * 4)
            var out = vImage_Buffer(data: dst, height: vImagePixelCount(nMel), width: vImagePixelCount(len), rowBytes: winFrames * 2)
            vImageConvert_PlanarFtoPlanar16F(&src, &out, 0)
        }
    }

    func embedRow(_ id: Int) -> [Float16] {
        embed.withUnsafeBytes { Array(UnsafeBufferPointer(start: $0.bindMemory(to: Float16.self).baseAddress! + id * hidden, count: hidden)) }
    }

    /// Cuts audio longer than `maxS` once at the quietest 100 ms between 35% and 65%, recursively.
    /// 20 s keeps prompt + audio (~275 positions) well inside the 512-position cache.
    static func pieces(_ x: ArraySlice<Float>, maxS: Double = 20) -> [ArraySlice<Float>] {
        guard Double(x.count) > maxS * 16000 else { return [x] }
        let hop = 1600, lo = x.count * 35 / 100 / hop, hi = x.count * 65 / 100 / hop
        let energy = { (i: Int) -> Float in x[(x.startIndex + i * hop)..<(x.startIndex + (i + 1) * hop)].reduce(0) { $0 + $1 * $1 } }
        let cut = x.startIndex + (lo..<hi).min { energy($0) < energy($1) }! * hop
        return pieces(x[..<cut], maxS: maxS) + pieces(x[cut...], maxS: maxS)
    }

    func transcribeLong(_ samples: [Float]) throws -> Result {
        let rs = try Self.pieces(samples[...]).map { try transcribe(Array($0)) }
        return Result(text: Self.join(rs.map(\.text)), hitEOS: rs.allSatisfy(\.hitEOS), tokens: rs.reduce(0) { $0 + $1.tokens }, melS: rs.reduce(0) { $0 + $1.melS },
                      encS: rs.reduce(0) { $0 + $1.encS }, prefillS: rs.reduce(0) { $0 + $1.prefillS }, decodeS: rs.reduce(0) { $0 + $1.decodeS })
    }

    /// Concatenates piece texts; a space goes between two pieces that meet at Latin text.
    static func join(_ parts: [String]) -> String {
        parts.map { $0.trimmingCharacters(in: .whitespaces) }.reduce("") { out, t in
            out.isEmpty || t.isEmpty || !(out.last!.isASCII && t.first!.isASCII) ? out + t : out + " " + t
        }
    }

    struct Result { let text: String; let hitEOS: Bool; let tokens: Int; let melS: Double, encS: Double, prefillS: Double, decodeS: Double; var ids: [Int] = [] }

    /// `cancelled` is polled before the encoder, the prefill and each decode step; a cancel throws `LlamaClean.Cancelled`.
    func transcribe(_ samples: [Float], cancelled: () -> Bool = { false }) throws -> Result {
        let t0 = Date()
        let (m, frames) = mel(samples)
        let t1 = Date()
        Self.trace?("mel \(frames) frames")
        if cancelled() { throw LlamaClean.Cancelled() }
        let audio = try encode(m, frames: frames)
        Self.trace?("encoded \(audio.count) tokens")
        let t2 = Date()
        let rows = prefix.map(embedRow) + audio + suffix.map(embedRow)
        precondition(rows.count < decoder.maxLen - 64, "audio too long for the \(decoder.maxLen)-position cache; cut it first")
        decoder.reset()
        if cancelled() { throw LlamaClean.Cancelled() }
        let next = try decoder.prefill(rows[...], start: 0)
        let t3 = Date()
        Self.trace?("prefilled \(rows.count)")
        let (text, out, eosHit) = try decodeFrom(next, pos: rows.count, cancelled: cancelled)
        var r = Result(text: text, hitEOS: eosHit, tokens: out, melS: t1.timeIntervalSince(t0), encS: t2.timeIntervalSince(t1),
                       prefillS: t3.timeIntervalSince(t2), decodeS: Date().timeIntervalSince(t3))
        r.ids = lastIds
        return r
    }

    /// `transcribe` as if the audio arrived live: each complete 8 s window is encoded and prefilled as soon as its last
    /// sample exists, with the mel scaled by the loudest frame heard so far. `afterStop` is the work left once the last
    /// sample arrives. One piece only (up to the cache size, about 20 s).
    func transcribeLive(_ x: [Float]) throws -> (result: Result, afterStop: Double, earlyWindows: Int) {
        let win = Self.winFrames * Self.hop, early = (x.count - 1) / win
        decoder.reset()
        var pos = 0, rows = prefix.map(embedRow)
        for w in 0..<early {
            let (m, frames) = mel(Array(x[..<((w + 1) * win)]))
            rows += try encode(m, frames: frames, fromWindow: w)
            _ = try decoder.prefill(rows[...], start: pos)
            pos += rows.count; rows = []
        }
        let t0 = Date()
        let (m, frames) = mel(x)
        rows += try encode(m, frames: frames, fromWindow: early) + suffix.map(embedRow)
        precondition(pos + rows.count < decoder.maxLen - 64, "audio too long for one piece")
        let next = try decoder.prefill(rows[...], start: pos)
        let (text, out, eosHit) = try decodeFrom(next, pos: pos + rows.count)
        let after = Date().timeIntervalSince(t0)
        return (Result(text: text, hitEOS: eosHit, tokens: out, melS: 0, encS: 0, prefillS: 0, decodeS: after), after, early)
    }

    private var lastIds: [Int] = []  // ids of the last decode, for draft replays
    /// Ids of an earlier transcript of the same recording so far: with a head that outputs every row's token, decoding
    /// checks up to 16 of them per call. Every draft is checked, so the transcript does not change. Empty: one per call.
    var earlyDraft: [Int] = []
    private(set) var steps = 0
    private func decodeFrom(_ first: Int, pos start: Int, cancelled: () -> Bool = { false }) throws -> (String, Int, Bool) {
        var next = first, out: [Int] = [], pos = start
        defer { lastIds = out }
        let src = earlyDraft.map { Int32($0) }, spec = !src.isEmpty && decoder.canVerify
        steps = 0
        while !eos.contains(next) && pos < decoder.maxLen - 1 && out.count < Self.decodeCap {
            out.append(next)
            if cancelled() { throw LlamaClean.Cancelled() }
            steps += 1
            guard spec else { next = try decoder.decode(embedRow(next), pos: pos); pos += 1; continue }
            let d = LlamaClean.draft(src: src, hist: out.map { Int32($0) }, k: min(Self.draftK, decoder.maxLen - 2 - pos)).toks.map(Int.init)
            let got = try decoder.verify(([next] + d).map(embedRow)[...], start: pos)
            var m = 0
            while m < d.count && got[m] == d[m] && !eos.contains(d[m]) { m += 1 }
            out += d[..<m]; pos += 1 + m; next = got[m]
        }
        let skip = out.firstIndex(of: asrText).map { $0 + 1 } ?? 0
        let body = try Self.commaAfterNo(Array(out[skip...])) { i in
            guard decoder.mode != .prefillOnly else { return nil }  // its head outputs tokens, not logits
            _ = try decoder.decode(embedRow(Self.no), pos: start + skip + i)  // rewrites the same KV row; the ids stay as decoded
            return decoder.lastLogits.map { l in
                let p = l.dataPointer.bindMemory(to: Float16.self, capacity: l.count)
                return Float(p[out[skip + i + 1]]) - Float(max(p[Self.comma], p[Self.asciiComma]))
            }
        }
        return (String(decoding: body.reduce(into: Data()) { $0.append(vocab[$1]) }, as: UTF8.self), out.count, eos.contains(next))
    }

    // Qwen3 token ids: 不, ，, ",", and the tokens that start the change after it (改成 换成 改为 改 换).
    static let no = 16530, comma = 3837, asciiComma = 11, change: Set = [116893, 113552, 109762, 22418, 71134]
    /// C6: the gap (decoded token's logit minus the comma's) below which 不 gets a comma. Synthetic speech: a pause after 不
    /// gave 0.7-7.3 for one voice and up to 10.2 for another; spoken straight through, 10.5-15.3 and 6.05 at the lowest.
    nonisolated(unsafe) static var commaGap: Float = 5.5
    nonisolated(unsafe) static var gaps: [Float] = []  // measurement: every gap the last decode read
    /// C6: a spoken "三点，不，改成四点" often comes out as "三点，不改成四点", which reads as a negation. At each 不 followed by
    /// 改成/换成/改为/改/换, `gap(i)` re-reads the step after the 不 at ids[i]; when the comma came close to the decoded token,
    /// the speaker paused after 不 and the comma goes back. nil (no logits) leaves the ids as decoded.
    static func commaAfterNo(_ ids: [Int], gap: (Int) throws -> Float?) rethrows -> [Int] {
        gaps = []
        var out = ids
        for i in ids.indices.dropLast().reversed() where ids[i] == no && change.contains(ids[i + 1]) {
            guard let g = try gap(i) else { continue }
            gaps.append(g)
            if g < commaGap { out.insert(comma, at: i + 1) }
        }
        return out
    }
}
