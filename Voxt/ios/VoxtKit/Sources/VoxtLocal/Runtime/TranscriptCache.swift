import Foundation

/// One recording's ASR state, shared by LiveReplay (timing) and LiveASRSession (keyboard path) so both cut, reuse and drop the
/// same way. `segmented`: cuts fixed once made (quietest 100 ms between 12 and 20 s into the open segment), so earlier segments
/// never change while recording goes on (L2); otherwise QwenASR.pieces, whose cuts move with the length. `prune`: keep only the
/// newest transcript per segment start (M6), so the cache holds one transcript per segment instead of every early draft.
final class TranscriptCache {
    let asr: QwenASR, asrSpec: Bool, segmented: Bool, prune: Bool
    private(set) var cuts: [Int] = []
    private(set) var cache: [String: QwenASR.Result] = [:]
    private var byStart: [Int: [Int]] = [:]
    init(asr: QwenASR, asrSpec: Bool, segmented: Bool, prune: Bool) {
        self.asr = asr; self.asrSpec = asrSpec; self.segmented = segmented; self.prune = prune
    }
    static func key(_ p: ArraySlice<Float>) -> String { "\(p.startIndex)-\(p.endIndex)" }
    var audioS: Double { Double(cache.keys.map { k -> Int in let p = k.split(separator: "-").compactMap { Int($0) }; return p[1] - p[0] }.reduce(0, +)) / 16000 }

    func pieces(_ x: [Float], _ n: Int) -> [ArraySlice<Float>] {
        guard segmented else { return Array(QwenASR.pieces(x[..<n])) }
        while n - (cuts.last ?? 0) > 20 * 16000 {
            let s = cuts.last ?? 0, hop = 1600
            let energy = { (i: Int) -> Float in x[(s + i * hop)..<(s + (i + 1) * hop)].reduce(0) { $0 + $1 * $1 } }
            cuts.append(s + (120..<200).min { energy($0) < energy($1) }! * hop)
        }
        let ends = cuts.filter { $0 < n } + [n]
        return zip([0] + ends.dropLast(), ends).map { x[$0..<$1] }
    }
    func text(_ p: ArraySlice<Float>) -> String? { cache[Self.key(p)]?.text }

    /// Transcript of the first n samples, reusing finished segments; nil if `stop()` says so.
    func transcript(_ x: [Float], _ n: Int, stop: () -> Bool) throws -> QwenASR.Result? {
        var rs: [QwenASR.Result] = []
        for p in pieces(x, n) {
            if stop() { return nil }
            let k = Self.key(p)
            if cache[k] == nil {
                asr.earlyDraft = asrSpec ? byStart[p.startIndex] ?? [] : []
                defer { asr.earlyDraft = [] }
                do { cache[k] = try asr.transcribe(Array(p), cancelled: stop) } catch is LlamaClean.Cancelled { return nil }
                byStart[p.startIndex] = cache[k]!.ids
                if prune { for old in cache.keys where old != k && old.hasPrefix("\(p.startIndex)-") { cache[old] = nil } }
            }
            rs.append(cache[k]!)
        }
        return QwenASR.Result(text: QwenASR.join(rs.map(\.text)), hitEOS: rs.allSatisfy(\.hitEOS), tokens: 0, melS: 0, encS: 0, prefillS: 0, decodeS: 0)
    }
    func reset() { cuts = []; cache = [:]; byStart = [:] }
}

/// One recording's cleanup on top of a TranscriptCache, shared by LiveReplay and LiveDictationSession. Not segmented: each early
/// pass cleans the whole transcript and the final reuses it (KV prefix and draft). Segmented (L2): each segment is cleaned once
/// when its cut is fixed, early passes clean only the open segment, and after stop only the last segment is cleaned; if it holds
/// a correction cue, the previous segment is cleaned again together with it (bounded, never the whole recording, which may not
/// fit the 4B context).
final class DictationCleanup {
    typealias Clean = (_ text: String, _ same: Bool, _ early: [Int32], _ cancelled: @escaping () -> Bool) throws -> LlamaClean.Result
    static let correctionCue = try! NSRegularExpression(pattern: #"不对|错了|说错|我是说|不是[^，,。]{1,8}[，,]\s*(?:而)?是|\bno wait\b|\b(?:oh )?no,? (?:it|that)(?:'s| was| is)\b|\bwait\b|\bI mean\b|\bactually\b|\bsorry\b|scratch that|\bcorrection\b|rephrase|let me start over|重新说|重说"#, options: [.caseInsensitive])
    static func hasCue(_ t: String) -> Bool { correctionCue.firstMatch(in: t, range: NSRange(t.startIndex..., in: t)) != nil }
    static func strip(_ t: String) -> String {
        t.replacingOccurrences(of: "<output>", with: "").replacingOccurrences(of: "</output>", with: "").trimmingCharacters(in: .whitespacesAndNewlines)
    }
    let tc: TranscriptCache, clean: Clean
    private var segClean: [Int: (text: String, cut: Bool)] = [:]
    private(set) var early: [Int32] = [], done = 0
    init(tc: TranscriptCache, clean: @escaping Clean) { self.tc = tc; self.clean = clean }

    /// One early pass over the first n samples, whose transcript is `wholeText`. Throws LlamaClean.Cancelled when cancelled.
    func earlyPass(_ x: [Float], _ n: Int, wholeText: String, cancelled: @escaping () -> Bool) throws {
        var text = wholeText
        if tc.segmented {
            let ps = tc.pieces(x, n)
            for p in ps.dropLast() where segClean[p.startIndex] == nil && !cancelled() {
                let r = try clean(tc.text(p)!, false, [], cancelled)
                segClean[p.startIndex] = (Self.strip(r.text), r.stop != .eos)
            }
            text = tc.text(ps.last!)!
        }
        early = try clean(text, done > 0 && segClean.isEmpty, [], cancelled).ids; done += 1
    }

    /// The final cleanup after stop. `segments` is 0 when the whole transcript was cleaned.
    func finish(_ x: [Float], fullText: String) throws -> Dictation.Cleanup {
        let ps = tc.pieces(x, x.count), fixed = Array(ps.dropLast())
        if fixed.isEmpty || fixed.contains(where: { segClean[$0.startIndex] == nil }) {
            // no segment was cleaned while recording: the early cleanups covered the whole text, so reuse them as when not segmented
            let reuse = !tc.segmented || segClean.isEmpty
            let fin = try clean(fullText, done > 0 && reuse, reuse ? early : [], { false })
            return Dictation.Cleanup(fin: fin, text: Self.strip(fin.text))
        }
        let tail = tc.text(ps.last!)!, gated = Self.hasCue(tail)
        let fin = gated ? try clean(QwenASR.join([tc.text(fixed.last!)!, tail]), false, [], { false }) : try clean(tail, false, early, { false })
        // A correction replaces the previous answer, including its stop reason.
        let kept = (gated ? fixed.dropLast() : fixed[...]).map { segClean[$0.startIndex]! }
        let text = (kept.map(\.text) + [Self.strip(fin.text)]).joined(separator: " ")
        return Dictation.Cleanup(fin: fin, text: text, segments: ps.count, gated: gated, earlierCut: kept.contains { $0.cut })
    }
    func reset() { segClean = [:]; early = []; done = 0 }
}
