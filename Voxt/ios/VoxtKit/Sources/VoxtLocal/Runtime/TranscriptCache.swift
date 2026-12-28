import Foundation
import VoxtKit

/// One recording's ASR state for LiveASRSession. Cuts are fixed once made (quietest 100 ms between 12 and 20 s into the open
/// segment), so earlier segments never change while recording goes on (L2). Only the newest transcript per segment start is
/// kept (M6), and an earlier pass of the same segment gives the ASR its drafts.
final class TranscriptCache {
    private let asr: () throws -> QwenASR
    private(set) var cuts: [Int] = []
    private(set) var cache: [String: QwenASR.Result] = [:]
    private var byStart: [Int: [Int]] = [:]
    private let prompt: String?
    init(asr: @escaping () throws -> QwenASR, prompt: String? = nil) { (self.asr, self.prompt) = (asr, prompt) }
    static func key(_ p: ArraySlice<Float>) -> String { "\(p.startIndex)-\(p.endIndex)" }

    func pieces(_ x: [Float], _ n: Int) -> [ArraySlice<Float>] {
        while n - (cuts.last ?? 0) > 20 * 16000 {
            let s = cuts.last ?? 0, hop = 1600
            let energy = { (i: Int) -> Float in x[(s + i * hop)..<(s + (i + 1) * hop)].reduce(0) { $0 + $1 * $1 } }
            cuts.append(s + (120..<200).min { energy($0) < energy($1) }! * hop)
        }
        let ends = cuts.filter { $0 < n } + [n]
        return zip([0] + ends.dropLast(), ends).map { x[$0..<$1] }
    }

    /// Transcript of the first n samples, reusing finished segments; nil if `stop()` says so.
    func transcript(_ x: [Float], _ n: Int, stop: () -> Bool) throws -> QwenASR.Result? {
        var rs: [QwenASR.Result] = []
        for p in pieces(x, n) {
            if stop() { return nil }
            let k = Self.key(p)
            if cache[k] == nil {
                let asr = try self.asr()
                asr.earlyDraft = byStart[p.startIndex] ?? []
                defer { asr.earlyDraft = [] }
                do { cache[k] = try asr.transcribe(Array(p), prompt: prompt, cancelled: stop) } catch is LlamaClean.Cancelled { return nil }
                byStart[p.startIndex] = cache[k]!.ids
                for old in cache.keys where old != k && old.hasPrefix("\(p.startIndex)-") { cache[old] = nil }
            }
            rs.append(cache[k]!)
        }
        return QwenASR.Result(text: QwenASR.join(rs.map(\.text)), hitEOS: rs.allSatisfy(\.hitEOS), tokens: 0, melS: 0, encS: 0, prefillS: 0, decodeS: 0,
                              language: SpokenLanguage.common(rs.filter { !$0.text.isEmpty }.map(\.language)))
    }
    func reset() { cuts = []; cache = [:]; byStart = [:] }
}
