import CoreML
import Foundation
import VoxtNewANEKit

/// Cohere Transcribe 2 on the Neural Engine (github.com/ultragtx/cohere-transcribe-coreml-ane).
/// The encoder (one model, or parts run in order) outputs the cross-attention K/V.
/// The 16-token decoder reads the prompt, checks the guess and checks prompt-lookup drafts.
/// The 1-token decoder decodes one token per call. This class keeps the KV cache.
final class CohereModel: ANEEngine {
    static let frames = 1200, encFrames = 150, cacheSlots = 128, q = 16
    static let kvHeads = 4, crossHeads = 8, headDim = 128, eos = 3
    static let masked = Float16(-1e4)

    /// Per window size, the encoder or its parts in order (hidden_out feeds the next part's hidden).
    let encoders: [(frames: Int, chain: [MLModel])]
    let layers: Int
    let decoderQ: MLModel, decoder1: MLModel
    let vocab: [Int: String]
    let ids: [String: Int]
    let mel = LogMel()

    var window: Double { Double(Self.frames) / 100 }
    var info: [String: String] { ["model": "cohere", "layers": "\(layers)", "encoderParts": "\(encoders.last!.chain.count)"] }

    /// Loads the compiled models in dir: encoder_<T> windows, or encoder_1200_p<i>of<N>, and the decoders.
    init(dir: URL) throws {
        let cfg = MLModelConfiguration()
        cfg.computeUnits = .cpuAndNeuralEngine
        let names = try FileManager.default.contentsOfDirectory(atPath: dir.path)
        func load(_ name: String) throws -> MLModel {
            try MLModel(contentsOf: dir.appendingPathComponent(name + ".mlmodelc"), configuration: cfg)
        }
        if let split = names.first(where: { $0.hasPrefix("encoder_1200_p0of") }),
           let parts = Int(split.dropFirst("encoder_1200_p0of".count).prefix { $0.isNumber }) {
            encoders = [(1200, try (0..<parts).map { try load("encoder_1200_p\($0)of\(parts)") })]
        } else {
            encoders = try [400, 800, 1200].filter { names.contains("encoder_\($0).mlmodelc") }.map { ($0, [try load("encoder_\($0)")]) }
        }
        guard !encoders.isEmpty else { throw ModelError.missing("encoder_*.mlmodelc in \(dir.path)") }
        decoderQ = try load("decoder_q16_c128_f150")
        decoder1 = try load("decoder_q1_c128_f150")
        layers = decoderQ.modelDescription.inputDescriptionsByName.keys.filter { $0.hasPrefix("k_cache_") }.count
        let raw = try JSONSerialization.jsonObject(with: Data(contentsOf: dir.appendingPathComponent("vocab.json"))) as? [String: String] ?? [:]
        vocab = Dictionary(uniqueKeysWithValues: raw.compactMap { k, v in Int(k).map { ($0, v) } })
        ids = Dictionary(vocab.map { ($0.value, $0.key) }, uniquingKeysWith: { a, _ in a })
    }

    enum ModelError: Error { case missing(String), invalidToken }

    func text(_ tokens: [Int]) -> String { pieceText(tokens, vocab: vocab) }

    /// ▁ <|startofcontext|> <|startoftranscript|> <|pnc|> <|verbatim|> <|lang|>
    func prompt(_ lang: String) -> [Int] {
        let code = lang.split(separator: "-").first.map { $0.lowercased() } ?? ""
        return [13764, 7, 4, 5, 221, ids["<|\(code)|>"] ?? 50]
    }

    func transcribe(_ audio: [Float], lang: String, guess: [Int], budget: Int) throws -> [Int] {
        let (cross, valid) = try encode(audio)
        return try decode(cross: cross, valid: valid, prompt: prompt(lang), guess: guess, budget: budget)
    }

    /// Runs the shortest encoder that fits the audio; returns the cross K/V and the valid encoder frame count.
    func encode(_ audio: [Float]) throws -> ([MLMultiArray], Int) {
        let f = mel.features(audio)
        let pick = encoders.firstIndex { $0.frames >= f.valid } ?? (encoders.count - 1)
        let T = encoders[pick].frames, n = min(T, f.valid)
        let feat = try MLMultiArray(shape: [1, NSNumber(value: T), NSNumber(value: LogMel.bins)], dataType: .float32)
        let p = feat.dataPointer.bindMemory(to: Float.self, capacity: T * LogMel.bins)
        p.initialize(repeating: 0, count: T * LogMel.bins)
        f.values.withUnsafeBufferPointer { src in p.update(from: src.baseAddress!, count: n * LogMel.bins) }
        let len = try MLMultiArray(shape: [1], dataType: .int32)
        len[0] = NSNumber(value: n)
        let lenV = MLFeatureValue(multiArray: len)
        var o = try encoders[pick].chain[0].prediction(from: MLDictionaryFeatureProvider(dictionary: [
            "input_features": MLFeatureValue(multiArray: feat), "feature_length": lenV]))
        for part in encoders[pick].chain.dropFirst() {
            o = try part.prediction(from: MLDictionaryFeatureProvider(dictionary: ["hidden": o.featureValue(for: "hidden_out")!, "feature_length": lenV]))
        }
        var cross: [MLMultiArray] = []
        for i in 0..<layers {
            for c in ["k", "v"] {
                guard let src = o.featureValue(for: "cross_\(c)_\(i)")?.multiArrayValue else { throw ModelError.missing("cross_\(c)_\(i)") }
                cross.append(src.shape[2].intValue == Self.encFrames ? src : try padFrames(src))
            }
        }
        var x = n
        for _ in 0..<3 { x = (x - 1) / 2 + 1 }
        return (cross, x)
    }

    /// A shorter encoder's K/V padded to the decoder's encFrames; the cross mask hides the padding.
    func padFrames(_ src: MLMultiArray) throws -> MLMultiArray {
        let F = src.shape[2].intValue
        let dst = try MLMultiArray(shape: [1, NSNumber(value: Self.crossHeads), NSNumber(value: Self.encFrames), NSNumber(value: Self.headDim)], dataType: .float16)
        memset(dst.dataPointer, 0, dst.count * 2)
        let ss = src.strides.map(\.intValue), ds = dst.strides.map(\.intValue)
        let sp = src.dataPointer.bindMemory(to: Float16.self, capacity: src.count)
        let dp = dst.dataPointer.bindMemory(to: Float16.self, capacity: dst.count)
        for h in 0..<Self.crossHeads {
            for f in 0..<F { memcpy(dp + h * ds[1] + f * ds[2], sp + h * ss[1] + f * ss[2], Self.headDim * 2) }
        }
        return dst
    }

    /// Greedy decode after the prompt. First checks the guess, q tokens per call.
    /// Then decodes one token per call; where the guess continues the last tokens,
    /// a draft taken from the guess is checked in the same call (prompt lookup).
    func decode(cross: [MLMultiArray], valid: Int, prompt: [Int], guess: [Int], budget: Int) throws -> [Int] {
        let cache = try DecoderCache(layers: layers, model: self, cross: cross, valid: valid)
        let budget = min(budget, Self.cacheSlots - prompt.count - 1)
        let seq = prompt + Array(guess.prefix(max(0, budget)))
        var pos = 0, next = Self.eos
        var out: [Int] = []
        while pos < seq.count {
            let chunk = Array(seq[pos..<min(seq.count, pos + Self.q)])
            let (pred, ok) = try autoreleasepool { () throws -> ([Int], Int) in
                let pred = try cache.run(chunk, keep: { pred in
                    var ok = chunk.count
                    for r in 0..<chunk.count {
                        let i = pos + r
                        if i + 1 < seq.count && i + 1 >= prompt.count && pred[r] != seq[i + 1] { ok = r + 1; break }
                    }
                    return ok
                })
                return pred
            }
            next = pred[ok - 1]
            if ok < chunk.count || pos + ok == seq.count { out = Array(seq[prompt.count..<(pos + ok)]); break }
            pos += ok
        }
        while next != Self.eos && out.count < budget && cache.filled < Self.cacheSlots {
            var draft: [Int] = []
            var best = -1
            for j in 0..<guess.count where guess[j] == next && (out.isEmpty || (j > 0 && guess[j - 1] == out.last!)) {
                if best < 0 || abs(j - out.count) < abs(best - out.count) { best = j }
            }
            let room = min(Self.q - 1, budget - out.count - 1, Self.cacheSlots - cache.filled - 1)
            if best >= 0 && room > 0 { draft = Array(guess[(best + 1)..<min(guess.count, best + 1 + room)]) }
            let input = [next] + draft
            let (pred, m) = try autoreleasepool { () throws -> ([Int], Int) in
                try cache.run(input, keep: { pred in
                    var m = 0
                    while m < draft.count && pred[m] == draft[m] { m += 1 }
                    return 1 + m
                })
            }
            out.append(next)
            out += draft[0..<(m - 1)]
            next = pred[m - 1]
        }
        return Array(out.prefix(budget))
    }
}

/// The KV cache for one decode and the decoder calls that fill it.
final class DecoderCache {
    let model: CohereModel
    let layers: Int
    var cache: [MLMultiArray] = []
    let cross: [MLMultiArray]
    let crossMask: MLMultiArray
    private(set) var filled = 0

    init(layers: Int, model: CohereModel, cross: [MLMultiArray], valid: Int) throws {
        self.model = model
        self.layers = layers
        self.cross = cross
        for _ in 0..<(2 * layers) {
            let a = try MLMultiArray(shape: [1, NSNumber(value: CohereModel.kvHeads), NSNumber(value: CohereModel.cacheSlots), NSNumber(value: CohereModel.headDim)], dataType: .float16)
            memset(a.dataPointer, 0, a.count * 2)
            cache.append(a)
        }
        crossMask = try MLMultiArray(shape: [1, 1, 1, NSNumber(value: CohereModel.encFrames)], dataType: .float16)
        let cm = crossMask.dataPointer.bindMemory(to: Float16.self, capacity: CohereModel.encFrames)
        for f in 0..<CohereModel.encFrames { cm[f] = f < valid ? 0 : CohereModel.masked }
    }

    /// Runs ids at the next positions: decoder1 for one id, decoderQ otherwise.
    /// Keeps the K/V of the first keep(predictions) ids. Returns the predictions and that count.
    func run(_ ids: [Int], keep: ([Int]) -> Int) throws -> ([Int], Int) {
        let Q = ids.count == 1 ? 1 : CohereModel.q
        let idA = try MLMultiArray(shape: [1, NSNumber(value: Q)], dataType: .int32)
        let posA = try MLMultiArray(shape: [1, NSNumber(value: Q)], dataType: .int32)
        let ip = idA.dataPointer.bindMemory(to: Int32.self, capacity: Q), pp = posA.dataPointer.bindMemory(to: Int32.self, capacity: Q)
        for r in 0..<Q { ip[r] = Int32(r < ids.count ? ids[r] : 0); pp[r] = Int32(filled + r) }
        let W = CohereModel.cacheSlots + Q
        let mask = try MLMultiArray(shape: [1, 1, NSNumber(value: Q), NSNumber(value: W)], dataType: .float16)
        let mp = mask.dataPointer.bindMemory(to: Float16.self, capacity: Q * W)
        for r in 0..<Q {
            for c in 0..<W { mp[r * W + c] = (c < filled || (c >= CohereModel.cacheSlots && c <= CohereModel.cacheSlots + r)) ? 0 : CohereModel.masked }
        }
        var d: [String: MLFeatureValue] = [
            "input_ids": MLFeatureValue(multiArray: idA), "position_ids": MLFeatureValue(multiArray: posA),
            "self_mask": MLFeatureValue(multiArray: mask), "cross_mask": MLFeatureValue(multiArray: crossMask)]
        for i in 0..<layers {
            d["cross_k_\(i)"] = MLFeatureValue(multiArray: cross[2 * i]); d["cross_v_\(i)"] = MLFeatureValue(multiArray: cross[2 * i + 1])
            d["k_cache_\(i)"] = MLFeatureValue(multiArray: cache[2 * i]); d["v_cache_\(i)"] = MLFeatureValue(multiArray: cache[2 * i + 1])
        }
        let o = try (Q == 1 ? model.decoder1 : model.decoderQ).prediction(from: MLDictionaryFeatureProvider(dictionary: d))
        guard let t = o.featureValue(for: "token")?.multiArrayValue else { throw CohereModel.ModelError.missing("token") }
        let tp = t.dataPointer.bindMemory(to: Int32.self, capacity: t.count), ts = t.strides.last!.intValue
        let pred = (0..<Q).map { Int(tp[$0 * ts]) }
        if pred.prefix(ids.count).contains(where: { !(0..<16384).contains($0) }) { throw CohereModel.ModelError.invalidToken }
        let n = keep(pred)
        for i in 0..<layers {
            for (j, c) in ["k", "v"].enumerated() {
                guard let src = o.featureValue(for: "new_\(c)_\(i)")?.multiArrayValue else { throw CohereModel.ModelError.missing("new_\(c)_\(i)") }
                let dst = cache[2 * i + j]
                let ss = src.strides.map(\.intValue), ds = dst.strides.map(\.intValue)
                let sp = src.dataPointer.bindMemory(to: Float16.self, capacity: src.count)
                let dp = dst.dataPointer.bindMemory(to: Float16.self, capacity: dst.count)
                for h in 0..<CohereModel.kvHeads {
                    for p in 0..<n { memcpy(dp + h * ds[1] + (filled + p) * ds[2], sp + h * ss[1] + p * ss[2], CohereModel.headDim * 2) }
                }
            }
        }
        filled += n
        return (pred, n)
    }
}
