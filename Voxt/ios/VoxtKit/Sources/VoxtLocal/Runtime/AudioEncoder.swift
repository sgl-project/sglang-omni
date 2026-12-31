import CoreML
import Foundation
#if canImport(CoreAI)
import CoreAI
#endif

/// Qwen3-ASR's audio encoder, one 8 s window per call.
protocol AudioEncoder: AnyObject {
    var hidden: Int { get }  // 1024 (0.6B) or 2048 (1.7B)
    /// The first `tokens` audio embeddings of the mel frames start..<start+len.
    func window(_ mel: [Float], frames: Int, start: Int, len: Int, tokens: Int) throws -> [[Float16]]
}

/// enc.mlmodelc: mel [1, 128, 800] and attention_mask [1, 1, 104, 104] -> audio_embeds [1, 104, hidden]
final class CoreMLAudioEncoder: AudioEncoder {
    private let model: MLModel
    let hidden: Int

    init(_ url: URL, units: MLComputeUnits) throws {
        let cfg = MLModelConfiguration()
        cfg.computeUnits = units
        model = try MLModel(contentsOf: url, configuration: cfg)
        hidden = model.modelDescription.outputDescriptionsByName["audio_embeds"]!.multiArrayConstraint!.shape.last!.intValue
    }

    func window(_ mel: [Float], frames: Int, start: Int, len: Int, tokens: Int) throws -> [[Float16]] {
        let side = QwenASR.winTokens
        let m = try QwenASR.f16([1, QwenASR.nMel, QwenASR.winFrames]), am = try QwenASR.f16([1, 1, side, side])
        QwenASR.window(mel, frames: frames, start: start, len: len, into: m.dataPointer)
        let ap = am.dataPointer.bindMemory(to: Float16.self, capacity: am.count)
        for r in 0..<side { for c in tokens..<side { ap[r * side + c] = -1e4 } }
        return try autoreleasepool {
            let out = try model.prediction(from: MLDictionaryFeatureProvider(dictionary: ["mel": m, "attention_mask": am]))
            let e = out.featureValue(for: "audio_embeds")!.multiArrayValue!
            let p = e.dataPointer.bindMemory(to: Float16.self, capacity: e.count)
            return (0..<tokens).map { Array(UnsafeBufferPointer(start: p + $0 * hidden, count: hidden)) }
        }
    }
}

#if canImport(CoreAI)
/// enc.aimodel: mel (1, 128, 800) and mask (1, 1, 1, 104) -> audio_embeds (1, 104, hidden)
@available(iOS 27.0, macOS 27.0, *)
final class CoreAIAudioEncoder: AudioEncoder {
    private let mel: CoreAIDecoder.Buffer, mask: CoreAIDecoder.Buffer, out: CoreAIDecoder.Buffer
    private let step: CoreAIDecoder.Step
    let hidden: Int

    init(_ url: URL) throws {
        guard let f = try CoreAIDecoder.load(url)["main"] else { throw CoreMLDecoder.fail("\(url.lastPathComponent) has no main") }
        mel = try .init(f, "mel"); mask = try .init(f, "mask"); out = try .init(f, "audio_embeds", output: true)
        step = .init(function: f, inputs: [("mel", mel), ("mask", mask)], outputs: [("audio_embeds", out)])
        hidden = out.shape[2]
    }

    func window(_ mel: [Float], frames: Int, start: Int, len: Int, tokens: Int) throws -> [[Float16]] {
        self.mel.clear(); mask.clear()
        QwenASR.window(mel, frames: frames, start: start, len: len, into: self.mel.p, stride: self.mel.strides[1])
        (mask.p + tokens).update(repeating: -1e4, count: mask.shape[3] - tokens)
        let step = step
        try CoreAIDecoder.blocking { try await step.run() }
        return (0..<tokens).map { Array(UnsafeBufferPointer(start: out.p + $0 * out.strides[1], count: hidden)) }
    }
}
#endif
