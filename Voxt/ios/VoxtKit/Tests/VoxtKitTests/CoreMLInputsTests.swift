#if canImport(VoxtLocal)
import Accelerate
import CoreML
import Foundation
import Testing
@testable import VoxtLocal

/// D1: the block-written decoder inputs equal the element-by-element ones they replaced.
struct CoreMLInputsTests {
    static func rowByRow(_ h: ArraySlice<[Float16]>, start: Int, q: Int, hidden: Int, maxLen: Int, theta: Double) -> [[Float16]] {
        let hd = CoreMLDecoder.headDim
        var hs = [Float16](repeating: 0, count: q * hidden), cs = [Float16](repeating: 0, count: q * hd), sn = cs
        var am = [Float16](repeating: -1e4, count: q * maxLen), up = [Float16](repeating: 0, count: maxLen * q), sel = [Float16](repeating: 0, count: q)
        for (j, row) in h.enumerated() {
            let pos = start + j
            for d in 0..<hidden { hs[j * hidden + d] = row[d] }
            for d in 0..<hd / 2 {
                let a = Double(pos) / pow(theta, Double(2 * d) / Double(hd))
                for half in 0..<2 { cs[j * hd + d + half * hd / 2] = Float16(cos(a)); sn[j * hd + d + half * hd / 2] = Float16(sin(a)) }
            }
            for k in 0...pos { am[j * maxLen + k] = 0 }
            up[pos * q + j] = 1
        }
        for j in h.count..<q { am[j * maxLen] = 0 }
        sel[h.count - 1] = 1
        return [hs, cs, sn, am, up, sel]
    }

    @Test(arguments: [(1, 1, 0), (64, 17, 40), (64, 64, 0), (8, 3, 250), (16, 16, 240)])
    func inputsAreTheRowByRowOnes(q: Int, rows: Int, start: Int) throws {
        let hidden = 32, maxLen = 256, theta = 1_000_000.0
        let h = (0..<rows).map { r in (0..<hidden).map { Float16(Float(r * hidden + $0) / 100) } }[...]
        let got = try CoreMLDecoder.inputs(h, start: start, q: q, hidden: hidden, maxLen: maxLen, theta: theta)
        let arrays = [got.0, got.1, got.2, got.3, got.4, got.5].map { a in
            Array(UnsafeBufferPointer(start: a.dataPointer.bindMemory(to: Float16.self, capacity: a.count), count: a.count))
        }
        let want = Self.rowByRow(h, start: start, q: q, hidden: hidden, maxLen: maxLen, theta: theta)
        for (i, (g, w)) in zip(arrays, want).enumerated() {
            #expect(g == w, "input \(i) differs")
        }
    }

    /// RES-01: the log-mel as it was computed before (lane G base), element loops around the same matrix products.
    static func oldMel(_ x: [Float], filters: [Float]) -> [Float] {
        let nFFT = QwenASR.nFFT, hop = QwenASR.hop, bins = QwenASR.bins, nMel = QwenASR.nMel, pad = nFFT / 2, n = x.count
        let window = (0..<nFFT).map { 0.5 - 0.5 * cos(2 * Float.pi * Float($0) / Float(nFFT)) }
        var cosT = [Float](repeating: 0, count: nFFT * bins), sinT = cosT
        for j in 0..<nFFT { for k in 0..<bins {
            let a = 2 * Double.pi * Double(j * k % nFFT) / Double(nFFT)
            cosT[j * bins + k] = Float(cos(a)); sinT[j * bins + k] = Float(-sin(a))
        } }
        var padded = [Float](repeating: 0, count: n + 2 * pad)
        for i in 0..<pad { padded[pad - 1 - i] = x[min(i + 1, n - 1)]; padded[pad + n + i] = x[max(n - 2 - i, 0)] }
        for i in 0..<n { padded[pad + i] = x[i] }
        let frames = n / hop
        var fr = [Float](repeating: 0, count: frames * nFFT)
        for t in 0..<frames { for j in 0..<nFFT { fr[t * nFFT + j] = padded[t * hop + j] * window[j] } }
        var re = [Float](repeating: 0, count: frames * bins), im = re
        vDSP_mmul(fr, 1, cosT, 1, &re, 1, vDSP_Length(frames), vDSP_Length(bins), vDSP_Length(nFFT))
        vDSP_mmul(fr, 1, sinT, 1, &im, 1, vDSP_Length(frames), vDSP_Length(bins), vDSP_Length(nFFT))
        var power = [Float](repeating: 0, count: frames * bins)
        for i in 0..<power.count { power[i] = re[i] * re[i] + im[i] * im[i] }
        var m = [Float](repeating: 0, count: frames * nMel)
        vDSP_mmul(power, 1, filters, 1, &m, 1, vDSP_Length(frames), vDSP_Length(nMel), vDSP_Length(bins))
        var top: Float = -.infinity
        for i in 0..<m.count { m[i] = log10(max(m[i], 1e-10)); top = max(top, m[i]) }
        var out = [Float](repeating: 0, count: frames * nMel)
        for t in 0..<frames { for b in 0..<nMel { out[b * frames + t] = (max(m[t * nMel + b], top - 8) + 4) / 4 } }
        return out
    }

    static let melFilters: [Float] = (0..<QwenASR.bins * QwenASR.nMel).map { i in
        let k = i / QwenASR.nMel, b = i % QwenASR.nMel, c = Float(b) * 1.55 + 1
        return max(0, 1 - abs(Float(k) - c) / 3) * 0.01  // one triangle per mel band, as the real bank has
    }

    static func audio(_ seconds: Double) -> [Float] {
        var r: UInt32 = 7
        return (0..<Int(seconds * 16000)).map { i in
            r = r &* 1_664_525 &+ 1_013_904_223
            let t = Float(i) / 16000
            return 0.3 * sin(2 * .pi * 220 * t) + 0.1 * sin(2 * .pi * 1830 * t) * sin(2 * .pi * 3 * t) + 0.02 * (Float(r >> 8) / 8_388_608 - 1)
        }
    }

    /// RES-01: the vDSP log-mel gives the old values to float rounding (the transcripts it feeds are compared on real
    /// audio in the lane G report).
    @Test(arguments: [0.05, 1.0, 15.0])
    func melMatchesTheScalarOne(seconds: Double) {
        let x = Self.audio(seconds)
        let got = QwenASR.mel(x, filters: Self.melFilters), want = Self.oldMel(x, filters: Self.melFilters)
        #expect(got.frames == x.count / QwenASR.hop && got.data.count == want.count)
        let err = zip(got.data, want).map { abs($0 - $1) }.max() ?? 0
        #expect(err < 1e-5, "max abs error \(err)")
    }

    /// RES-01: the device builds are Debug (-Onone), where the old element loops cost 40-200 ms per transcription; the
    /// vDSP log-mel must stay several times cheaper there.
    @Test func melIsNotElementLoops() {
        #if DEBUG
        let x = Self.audio(15)
        func best(_ f: () -> Void) -> UInt64 {
            (0..<3).map { _ in let t = DispatchTime.now().uptimeNanoseconds; f(); return DispatchTime.now().uptimeNanoseconds - t }.min()!
        }
        let fast = best { _ = QwenASR.mel(x, filters: Self.melFilters) }
        let old = best { _ = Self.oldMel(x, filters: Self.melFilters) }
        #expect(fast * 4 < old, "vDSP \(fast / 1000) us, old \(old / 1000) us")
        #endif
    }

    /// RES-01: the encoder window written by vImage is bit for bit the element-by-element Float16 conversion.
    @Test(arguments: [(0, 800), (800, 800), (1600, 337), (0, 1)])
    func melWindowIsTheElementOne(start: Int, len: Int) {
        let x = Self.audio(25), (m, frames) = QwenASR.mel(x, filters: Self.melFilters)
        var got = [Float16](repeating: 0, count: QwenASR.nMel * QwenASR.winFrames), want = got
        got.withUnsafeMutableBytes { QwenASR.window(m, frames: frames, start: start, len: len, into: $0.baseAddress!) }
        for b in 0..<QwenASR.nMel { for t in 0..<len { want[b * QwenASR.winFrames + t] = Float16(m[b * frames + start + t]) } }
        #expect(got.map(\.bitPattern) == want.map(\.bitPattern))
    }

    /// RES-01: in the Debug device builds the vImage window must stay several times cheaper than the element loop.
    @Test func melWindowIsNotAnElementLoop() {
        #if DEBUG
        let x = Self.audio(9), (m, frames) = QwenASR.mel(x, filters: Self.melFilters), w = QwenASR.winFrames
        var buf = [Float16](repeating: 0, count: QwenASR.nMel * w)
        func best(_ f: () -> Void) -> UInt64 {
            (0..<5).map { _ in let t = DispatchTime.now().uptimeNanoseconds; f(); return DispatchTime.now().uptimeNanoseconds - t }.min()!
        }
        let fast = best { buf.withUnsafeMutableBytes { QwenASR.window(m, frames: frames, start: 0, len: w, into: $0.baseAddress!) } }
        let loop = best { buf.withUnsafeMutableBufferPointer { mp in
            for b in 0..<QwenASR.nMel { for t in 0..<w { mp[b * w + t] = Float16(m[b * frames + t]) } }
        } }
        #expect(fast * 4 < loop, "vImage \(fast / 1000) us, loop \(loop / 1000) us")
        #endif
    }

    /// D2: with the switch off a prompt that leaves fewer than maxTokens positions is refused; with it on, the
    /// output shrinks to what is left, down to minOutput.
    @Test func outputBudgetShrinksOnlyWithTheSwitch() {
        #expect(CoreMLClean.outputBudget(prompt: 1000, maxTokens: 512, capacity: 2048, fit: false) == 512)
        #expect(CoreMLClean.outputBudget(prompt: 1078, maxTokens: 512, capacity: 1536, fit: false) == nil)
        #expect(CoreMLClean.outputBudget(prompt: 1078, maxTokens: 512, capacity: 1536, fit: true) == 458)
        #expect(CoreMLClean.outputBudget(prompt: 1500, maxTokens: 512, capacity: 1536, fit: true) == nil)
        #expect(CoreMLClean.outputBudget(prompt: 0, maxTokens: 512, capacity: 1536, fit: true) == nil)
    }

    /// M4: the edges of the budget. With fit, 64 positions left is the least that still runs (63 is refused); an exact
    /// fit of prompt + maxTokens keeps the full budget; at KV 1280 a 1100-token prompt runs only with fit.
    /// M5 dual cursor: the early draft is tried first; with its cursor set it drafts two past it when nothing matches.
    @Test func draftPickWithAnEarlyCursor() {
        let early: [Int32] = [1, 2, 3, 4, 5], src: [Int32] = [9, 8, 7]
        var p = CoreMLClean.pick(src: src, early: early, hist: [2], k: 4, cursor: -1, earlyCursor: -1)
        #expect(p.toks == [3, 4, 5] && p.fromEarly && p.at == 2)
        p = CoreMLClean.pick(src: src, early: early, hist: [99], k: 4, cursor: -1, earlyCursor: -1)
        #expect(p.toks.isEmpty && !p.fromEarly)
        p = CoreMLClean.pick(src: src, early: early, hist: [99], k: 4, cursor: -1, earlyCursor: 1)
        #expect(p.toks == [4, 5] && p.fromEarly && p.at == 3)
        p = CoreMLClean.pick(src: src, early: [], hist: [99], k: 4, cursor: 0, earlyCursor: 1)
        #expect(p.toks == [7] && !p.fromEarly)
        #expect(CoreMLClean.pick(src: src, early: early, hist: [2], k: 0, cursor: -1, earlyCursor: -1).toks.isEmpty)
    }

    @Test func outputBudgetEdges() {
        let cap = 1536
        #expect(CoreMLClean.outputBudget(prompt: cap - 63, maxTokens: 512, capacity: cap, fit: true) == nil)
        #expect(CoreMLClean.outputBudget(prompt: cap - 64, maxTokens: 512, capacity: cap, fit: true) == 64)
        #expect(CoreMLClean.outputBudget(prompt: cap - 65, maxTokens: 512, capacity: cap, fit: true) == 65)
        #expect(CoreMLClean.outputBudget(prompt: cap - 512, maxTokens: 512, capacity: cap, fit: false) == 512)
        #expect(CoreMLClean.outputBudget(prompt: cap - 511, maxTokens: 512, capacity: cap, fit: false) == nil)
        #expect(CoreMLClean.outputBudget(prompt: cap - 511, maxTokens: 512, capacity: cap, fit: true) == 511)
        #expect(CoreMLClean.outputBudget(prompt: 1100, maxTokens: 512, capacity: 1280, fit: false) == nil)
        #expect(CoreMLClean.outputBudget(prompt: 1100, maxTokens: 512, capacity: 1280, fit: true) == 180)
        #expect(CoreMLClean.outputBudget(prompt: 1217, maxTokens: 512, capacity: 1280, fit: true) == nil)
    }

    /// D1: verify picks the smallest extra graph that holds the rows, and the full graph when none is configured.
    @Test func verifyRunsOnTheSmallestGraphThatFits() {
        let sizes = [32, 8, 16]
        #expect([1, 8, 9, 16, 17, 32, 33, 64].map { CoreMLDecoder.graph(rows: $0, sizes: sizes, q: 64) } == [8, 8, 16, 16, 32, 32, 64, 64])
        #expect(CoreMLDecoder.graph(rows: 3, sizes: [], q: 64) == 64)
        #expect(CoreMLDecoder.graph(rows: 3, sizes: [64, 128], q: 64) == 64)
    }

    /// M2: the final-input fingerprint tells two inputs of the same length apart.
    @Test func sampleFingerprintSeesContentNotOnlyLength() {
        #expect(LocalModels.fingerprint([]) == "cbf29ce484222325")
        let a: [Float] = [0.1, -0.2, 0.3], b: [Float] = [0.1, -0.2, 0.30001]
        #expect(LocalModels.fingerprint(a) == LocalModels.fingerprint(a))
        #expect(LocalModels.fingerprint(a) != LocalModels.fingerprint(b))
        #expect(LocalModels.fingerprint([0, 1]) != LocalModels.fingerprint([1, 0]))
    }
}
#endif
