import CoreML
import Foundation
import VoxtNewANEKit

/// One Nemotron 3 diarization step on the Neural Engine, loaded from diar_step_l<L>.mlmodelc in dir.
/// Inputs: embeds [1, L, 512] and mask [1, L]. Output: logits [1, 8L, 8].
/// The same dir holds embedder.f32 ([512][1024]) and silence.f32 ([512]), which run on the CPU.
final class NemotronStep: DiarStep {
    let model: MLModel
    let length: Int
    let embedder: [Float], silence: [Float]

    init(dir: URL) throws {
        let fm = FileManager.default
        guard let name = try fm.contentsOfDirectory(atPath: dir.path).first(where: { $0.hasPrefix("diar_step_l") && $0.hasSuffix(".mlmodelc") }),
              let l = Int(name.dropFirst("diar_step_l".count).prefix { $0.isNumber }) else {
            throw CocoaError(.fileNoSuchFile)
        }
        let cfg = MLModelConfiguration()
        cfg.computeUnits = .cpuAndNeuralEngine
        model = try MLModel(contentsOf: dir.appendingPathComponent(name), configuration: cfg)
        length = l
        func floats(_ f: String) throws -> [Float] {
            try Data(contentsOf: dir.appendingPathComponent(f)).withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        }
        embedder = try floats("embedder.f32")
        silence = try floats("silence.f32")
        // A step takes the speaker cache, the FIFO, a chunk and its look-ahead.
        guard l >= Diarization.window, embedder.count == 512 * 1024, silence.count == 512 else {
            throw CocoaError(.fileReadCorruptFile)
        }
    }

    func logits(_ frames: [[Float]]) throws -> [[Float]] {
        guard frames.count <= length, frames.allSatisfy({ $0.count == 512 }) else { throw CocoaError(.coderInvalidValue) }
        let e = try MLMultiArray(shape: [1, NSNumber(value: length), 512], dataType: .float32)
        let m = try MLMultiArray(shape: [1, NSNumber(value: length)], dataType: .float32)
        let ep = e.dataPointer.bindMemory(to: Float.self, capacity: length * 512)
        let mp = m.dataPointer.bindMemory(to: Float.self, capacity: length)
        ep.initialize(repeating: 0, count: length * 512)
        mp.initialize(repeating: 0, count: length)
        for (i, f) in frames.enumerated() {
            f.withUnsafeBufferPointer { (ep + i * 512).update(from: $0.baseAddress!, count: 512) }
            mp[i] = 1
        }
        let o = try model.prediction(from: MLDictionaryFeatureProvider(dictionary: ["embeds": e, "mask": m]))
        guard let lg = o.featureValue(for: "logits")?.multiArrayValue else { throw CocoaError(.coderValueNotFound) }
        let n = frames.count * 8, st = lg.strides.map(\.intValue)
        var out: [[Float]] = []
        out.reserveCapacity(n)
        if lg.dataType == .float32 {
            let p = lg.dataPointer.bindMemory(to: Float.self, capacity: lg.count)
            for t in 0..<n { out.append((0..<8).map { p[t * st[1] + $0 * st[2]] }) }
        } else {
            let p = lg.dataPointer.bindMemory(to: Float16.self, capacity: lg.count)
            for t in 0..<n { out.append((0..<8).map { Float(p[t * st[1] + $0 * st[2]]) }) }
        }
        return out
    }
}
