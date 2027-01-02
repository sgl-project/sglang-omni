import Accelerate
import CoreML
import Foundation
import VoxtKit

// Qwen3-ASR: 16 kHz mono samples in, text out. A folder with enc.aimodel runs on Core AI (iOS 27), any other on Core ML.
// Models (from convert_encoder.py / convert_decoder.py + merge.py, compiled to .mlmodelc):
//   enc.mlmodelc            one 8 s window: mel [1,128,800] -> audio_embeds [1,104,1024]
//   dec_<a>-<b>.mlmodelc    layers a..<b, functions `prefill` (64 tokens) and `decode` (1 token); the last one
//                           also has the final norm and lm_head (0.6B: 0-14, 14-28; 1.7B: 0-8, 8-16, 16-24, 24-28)
// or on Core AI enc.aimodel (AudioEncoder.swift), chunk_<a>-<b>.aimodel and head.aimodel (CoreAIDecoder.swift).
// Assets (export_assets.py): mel_filters.f32, the embeddings (EmbedTable), vocab.bin, prompt.json.
final class QwenASR {
    static let nFFT = 400, hop = 160, nMel = 128, bins = 201
    static let winFrames = 800, winTokens = 104

    nonisolated(unsafe) static var trace: ((String) -> Void)?
    nonisolated(unsafe) static var draftK = 16  // ASR draft length when replaying an early transcript
    nonisolated(unsafe) static var decodeCap = Int.max  // tests only: stop before EOS to exercise the incomplete path
    private let enc: any AudioEncoder
    let decoder: any CleanDecoder
    let filters: [Float]  // [bins x nMel]
    var hidden: Int { enc.hidden }
    let embed: EmbedTable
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

    private static let assetCacheLock = NSLock()
    nonisolated(unsafe) private static var filtersCache: [String: (size: UInt64, mtime: TimeInterval, values: [Float])] = [:]
    nonisolated(unsafe) private static var vocabCache: [String: (size: UInt64, mtime: TimeInterval, values: [Data])] = [:]

    private static func fileStamp(_ url: URL) -> (size: UInt64, mtime: TimeInterval) {
        let attrs = try? FileManager.default.attributesOfItem(atPath: url.path)
        let size = (attrs?[.size] as? NSNumber)?.uint64Value ?? 0
        let mtime = (attrs?[.modificationDate] as? Date)?.timeIntervalSince1970 ?? 0
        return (size, mtime)
    }

    private static func cachedFilters(at url: URL) throws -> [Float] {
        let stamp = fileStamp(url)
        if stamp.size > 0, let hit = assetCacheLock.withLock({ filtersCache[url.path] }),
           hit.size == stamp.size, hit.mtime == stamp.mtime {
            return hit.values
        }
        let f = try Data(contentsOf: url)
        let values = f.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        if stamp.size > 0 {
            assetCacheLock.withLock { filtersCache[url.path] = (stamp.size, stamp.mtime, values) }
        }
        return values
    }

    private static func cachedVocab(at url: URL) throws -> [Data] {
        let stamp = fileStamp(url)
        if stamp.size > 0, let hit = assetCacheLock.withLock({ vocabCache[url.path] }),
           hit.size == stamp.size, hit.mtime == stamp.mtime {
            return hit.values
        }
        let v = try Data(contentsOf: url)
        let values: [Data] = v.withUnsafeBytes { raw in
            let u = raw.bindMemory(to: UInt32.self)
            let n = Int(u[0]), base = 4 * (n + 2)
            return (0..<n).map { i in v.subdata(in: (base + Int(u[1 + i]))..<(base + Int(u[2 + i]))) }
        }
        if stamp.size > 0 {
            assetCacheLock.withLock { vocabCache[url.path] = (stamp.size, stamp.mtime, values) }
        }
        return values
    }

    init(models: URL, assets: URL, units: MLComputeUnits = .cpuAndNeuralEngine) throws {
        let t0 = Date()
        if Self.usesCoreAI(models) {
            (enc, decoder) = try Self.coreAI(models)
        } else {
            enc = try CoreMLAudioEncoder(models.appendingPathComponent("enc.mlmodelc"), units: LocalEngines.encoderUnits)
            CoreMLDecoder.trace?("load enc.mlmodelc main \(Int(Date().timeIntervalSince(t0) * 1000)) ms")  // MEM-02
            decoder = try CoreMLDecoder(models: models, theta: 1_000_000, units: units)
        }
        filters = try Self.cachedFilters(at: assets.appendingPathComponent("mel_filters.f32"))
        embed = try EmbedTable(assets, hidden: decoder.hidden)
        vocab = try Self.cachedVocab(at: assets.appendingPathComponent("vocab.bin"))
        let p = try JSONSerialization.jsonObject(with: Data(contentsOf: assets.appendingPathComponent("prompt.json"))) as! [String: Any]
        prefix = p["prefix"] as! [Int]; suffix = p["suffix"] as! [Int]
        eos = Set(p["eos"] as! [Int]); asrText = p["asr_text"] as! Int
    }

    static func usesCoreAI(_ models: URL) -> Bool {
        FileManager.default.fileExists(atPath: models.appendingPathComponent("enc.aimodel").path)
    }

    private static func coreAI(_ models: URL) throws -> (any AudioEncoder, any CleanDecoder) {
        #if canImport(CoreAI)
        if #available(iOS 27.0, macOS 27.0, *) {
            return (try CoreAIAudioEncoder(models.appendingPathComponent("enc.aimodel")), try CoreAIDecoder(models: models, theta: 1_000_000))
        }
        #endif
        throw CoreMLDecoder.fail("this recognition model needs iOS 27")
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
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    Int32(frames), Int32(Self.bins), Int32(Self.nFFT),
                    1.0, fr, Int32(Self.nFFT), cosT, Int32(Self.bins), 0.0, &re, Int32(Self.bins))
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    Int32(frames), Int32(Self.bins), Int32(Self.nFFT),
                    1.0, fr, Int32(Self.nFFT), sinT, Int32(Self.bins), 0.0, &im, Int32(Self.bins))
        var power = [Float](repeating: 0, count: frames * Self.bins)
        vDSP_vmma(re, 1, re, 1, im, 1, im, 1, &power, 1, vDSP_Length(power.count))  // re*re + im*im
        var m = [Float](repeating: 0, count: frames * Self.nMel)  // [frames x nMel]
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    Int32(frames), Int32(Self.nMel), Int32(Self.bins),
                    1.0, power, Int32(Self.bins), filters, Int32(Self.nMel), 0.0, &m, Int32(Self.nMel))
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
        var rows: [[Float16]] = []
        var start = fromWindow * Self.winFrames
        while start < frames {
            let len = min(Self.winFrames, frames - start), n = Self.tokens(len)
            rows += try enc.window(mel, frames: frames, start: start, len: len, tokens: n)
            start += Self.winFrames
        }
        return rows
    }

    /// Mel frames start..<start+len of every band as Float16 into one encoder window [nMel x winFrames]. RES-01: one
    /// vImage call, the same rounding as Float16(x) per element (melWindowIsTheElementOne); the element loop cost about
    /// 7 ms per window in the Debug device builds.
    static func window(_ mel: [Float], frames: Int, start: Int, len: Int, into dst: UnsafeMutableRawPointer, stride: Int = winFrames) {
        mel.withUnsafeBufferPointer { p in
            var src = vImage_Buffer(data: UnsafeMutableRawPointer(mutating: p.baseAddress! + start), height: vImagePixelCount(nMel),
                                    width: vImagePixelCount(len), rowBytes: frames * 4)
            var out = vImage_Buffer(data: dst, height: vImagePixelCount(nMel), width: vImagePixelCount(len), rowBytes: stride * 2)
            vImageConvert_PlanarFtoPlanar16F(&src, &out, 0)
        }
    }

    func embedRow(_ id: Int) -> [Float16] {
        embed.row(id)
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

    /// The system prompt's tokens, at most `hintCap`: a 20 s piece (about 275 positions) and its transcript fit beside them.
    /// Qwen's token ids are in the order of its merges, so the pair whose joined token has the lowest id merges first.
    func hint(_ prompt: String?) -> [Int] {
        guard let prompt, !prompt.isEmpty else { return [] }
        if hinted.prompt != prompt {
            let ids = Dictionary(zip(vocab.prefix(Qwen3ASRBPE.endOfTextID), 0...), uniquingKeysWith: { a, _ in a })
            hinted = (prompt, Array(Tokenizer.words(prompt).flatMap { Self.merge($0, ids) }.prefix(Self.hintCap)))
        }
        return hinted.ids
    }
    static let hintCap = 100
    private var hinted: (prompt: String, ids: [Int]) = ("", [])
    static func merge(_ word: String, _ ids: [Data: Int]) -> [Int] {
        var parts = word.utf8.map { Data([$0]) }
        while let best = zip(parts, parts.dropFirst()).enumerated().compactMap({ i, p in ids[p.0 + p.1].map { (id: $0, at: i) } }).min(by: { $0.id < $1.id }) {
            parts[best.at] += parts.remove(at: best.at + 1)
        }
        return parts.compactMap { ids[$0] }
    }

    func transcribeLong(_ samples: [Float], prompt: String? = nil) throws -> Result {
        let rs = try Self.pieces(samples[...]).map { try transcribe(Array($0), prompt: prompt) }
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
    /// `prompt`: the dictionary's terms, as the model's system message.
    func transcribe(_ samples: [Float], prompt: String? = nil, cancelled: () -> Bool = { false }) throws -> Result {
        try Self.whole(prompt, audioSeconds: Double(samples.count) / 16000.0) { try transcribeOnce(samples, prompt: $0, cancelled: cancelled) }
    }

    /// Detects when Qwen3-ASR echoes its system/context prompt verbatim on a short or silent clip.
    static func looksLikePromptEcho(transcript: String, prompt: String?, audioSeconds: Double) -> Bool {
        guard let prompt, !prompt.isEmpty else { return false }
        let trimmed = transcript.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return false }

        let lowerTranscript = trimmed.lowercased()
        let lowerPrompt = prompt.lowercased()
        let boilerplateMarkers = ["关于说话内容", "以下词条", "这段录音", "供语音识别参考", "context:", "terms:"]
        for marker in boilerplateMarkers {
            if lowerPrompt.contains(marker) && lowerTranscript.contains(marker) {
                return true
            }
        }

        let norm = { (s: String) -> String in
            String(s.lowercased().unicodeScalars.filter { scalar in
                CharacterSet.alphanumerics.contains(scalar)
                    || (0x4E00...0x9FFF).contains(scalar.value)
                    || (0x3400...0x4DBF).contains(scalar.value)
                    || (0x3040...0x30FF).contains(scalar.value)
                    || (0xAC00...0xD7AF).contains(scalar.value)
            })
        }
        let nt = norm(trimmed)
        let np = norm(prompt)
        guard nt.count >= 12, np.count >= 12 else { return false }
        let suspiciousLength = audioSeconds < 2.5 || Double(nt.count) > max(12.0, audioSeconds * 14.0)
        guard suspiciousLength else { return false }
        if np.contains(nt) { return true }
        let chars = Array(nt)
        let win = 12
        if chars.count >= win {
            for i in 0...(chars.count - win) {
                if np.contains(String(chars[i..<(i + win)])) {
                    return true
                }
            }
        }
        return false
    }

    /// A full dictionary leaves a 20 s piece about 137 tokens: speech above about 6.8 tokens/s ends without an end token,
    /// which the app reports as an error. Without the dictionary there is room for 100 more.
    /// Also re-runs without the prompt when a short/silent clip echoes the system prompt verbatim.
    static func whole(_ prompt: String?, audioSeconds: Double = .infinity, _ run: (String?) throws -> Result) rethrows -> Result {
        let r = try run(prompt)
        guard !(prompt ?? "").isEmpty else { return r }
        if !r.hitEOS || looksLikePromptEcho(transcript: r.text, prompt: prompt, audioSeconds: audioSeconds) {
            return try run(nil)
        }
        return r
    }

    private func transcribeOnce(_ samples: [Float], prompt: String?, cancelled: () -> Bool) throws -> Result {
        let t0 = Date()
        let (m, frames) = mel(samples)
        let t1 = Date()
        Self.trace?("mel \(frames) frames")
        if cancelled() { throw LlamaClean.Cancelled() }
        let audio = try encode(m, frames: frames)
        Self.trace?("encoded \(audio.count) tokens")
        let t2 = Date()
        let system = prefix.firstIndex(of: Qwen3ASRBPE.imEndID) ?? prefix.endIndex
        let rows = (prefix[..<system] + hint(prompt) + prefix[system...]).map(embedRow) + audio + suffix.map(embedRow)
        precondition(rows.count < decoder.maxLen - 64, "audio too long for the \(decoder.maxLen)-position cache; cut it first")
        decoder.reset()
        if cancelled() { throw LlamaClean.Cancelled() }
        let next = try decoder.prefill(rows[...], start: 0)
        let t3 = Date()
        Self.trace?("prefilled \(rows.count)")
        let (text, out, eosHit) = try decodeFrom(next, pos: rows.count, seconds: Double(samples.count) / 16000, cancelled: cancelled)
        var r = Result(text: text, hitEOS: eosHit, tokens: out, melS: t1.timeIntervalSince(t0), encS: t2.timeIntervalSince(t1),
                       prefillS: t3.timeIntervalSince(t2), decodeS: Date().timeIntervalSince(t3))
        r.ids = lastIds
        return r
    }

    private var lastIds: [Int] = []  // ids of the last decode, for draft replays
    /// Ids of an earlier transcript of the same recording so far: with a head that outputs every row's token, decoding
    /// checks up to 16 of them per call. Every draft is checked, so the transcript does not change. Empty: one per call.
    var earlyDraft: [Int] = []
    private(set) var steps = 0
    private func decodeFrom(_ first: Int, pos start: Int, seconds: Double, cancelled: () -> Bool = { false }) throws -> (String, Int, Bool) {
        var next = first, out: [Int] = [], pos = start, looped = false
        defer { lastIds = out }
        let src = earlyDraft.map { Int32($0) }, spec = !src.isEmpty && decoder.canVerify
        steps = 0
        while !eos.contains(next) && pos < decoder.maxLen - 1 && out.count < Self.decodeCap {
            out.append(next)
            if cancelled() { throw LlamaClean.Cancelled() }
            if let kept = Qwen3ASRANERepetitionGuard.runawayTrimIndex(out, audioSeconds: seconds, atLimit: pos + 1 >= decoder.maxLen - 1) {
                out = Array(out[..<kept]); looped = true
                break
            }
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
            _ = try decoder.decode(embedRow(Self.no), pos: start + skip + i)  // rewrites the same KV row; the ids stay as decoded
            guard let l = decoder.lastLogits([out[skip + i + 1], Self.comma, Self.asciiComma]) else { return nil }
            return l[0] - max(l[1], l[2])
        }
        return (String(decoding: body.reduce(into: Data()) { $0.append(vocab[$1]) }, as: UTF8.self), out.count, looped || eos.contains(next))
    }

    // Qwen3 token ids: 不, ，, ",", and the tokens that start the change after it (改成 换成 改为 改 换).
    static let no = 16530, comma = 3837, asciiComma = 11, change: Set = [116893, 113552, 109762, 22418, 71134]
    /// C6: the gap (decoded token's logit minus the comma's) below which 不 gets a comma. Synthetic speech: a pause after 不
    /// gave 0.7-7.3 for one voice and up to 10.2 for another; spoken straight through, 10.5-15.3 and 6.05 at the lowest.
    static let commaGap: Float = 5.5
    /// C6: a spoken "三点，不，改成四点" often comes out as "三点，不改成四点", which reads as a negation. At each 不 followed by
    /// 改成/换成/改为/改/换, `gap(i)` re-reads the step after the 不 at ids[i]; when the comma came close to the decoded token,
    /// the speaker paused after 不 and the comma goes back. nil (no logits) leaves the ids as decoded.
    static func commaAfterNo(_ ids: [Int], gap: (Int) throws -> Float?) rethrows -> [Int] {
        var out = ids
        for i in ids.indices.dropLast().reversed() where ids[i] == no && change.contains(ids[i + 1]) {
            guard let g = try gap(i) else { continue }
            if g < commaGap { out.insert(comma, at: i + 1) }
        }
        return out
    }
}
