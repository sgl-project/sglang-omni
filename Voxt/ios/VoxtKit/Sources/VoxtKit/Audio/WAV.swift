#if canImport(Accelerate)
import Accelerate
#endif
import Foundation

/// A finished recording: 16 kHz mono samples, written as a WAV file for
/// the speech engines.
public struct Recording: Sendable, Equatable {
    public static let sampleRate = 16_000

    public var samples: [Float]

    public init(samples: [Float]) {
        self.samples = samples
    }

    public var duration: TimeInterval { Double(samples.count) / Double(Self.sampleRate) }

    /// The recording as 16-bit PCM WAV.
    public func wav() -> Data {
        WAV.encode(samples, sampleRate: Self.sampleRate)
    }

    /// Writes the WAV into directory and returns its URL.
    public func write(to directory: URL, name: String = UUID().uuidString) throws -> URL {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let url = directory.appendingPathComponent(name).appendingPathExtension("wav")
        try wav().write(to: url, options: .atomic)
        return url
    }
}

public enum WAV {
    /// Mono float samples (-1...1, clipped) as a 16-bit PCM WAV file.
    public static func encode(_ samples: [Float], sampleRate: Int) -> Data {
        let dataBytes = samples.count * 2
        var out = Data(count: 44 + dataBytes)
        out.withUnsafeMutableBytes { raw in
            @inline(__always) func storeU8(_ value: UInt8, at offset: Int) {
                raw.storeBytes(of: value, toByteOffset: offset, as: UInt8.self)
            }
            @inline(__always) func storeU16(_ value: UInt16, at offset: Int) {
                raw.storeBytes(of: value.littleEndian, toByteOffset: offset, as: UInt16.self)
            }
            @inline(__always) func storeU32(_ value: UInt32, at offset: Int) {
                raw.storeBytes(of: value.littleEndian, toByteOffset: offset, as: UInt32.self)
            }
            // "RIFF"
            storeU8(0x52, at: 0); storeU8(0x49, at: 1); storeU8(0x46, at: 2); storeU8(0x46, at: 3)
            storeU32(UInt32(36 + dataBytes), at: 4)
            // "WAVEfmt "
            storeU8(0x57, at: 8); storeU8(0x41, at: 9); storeU8(0x56, at: 10); storeU8(0x45, at: 11)
            storeU8(0x66, at: 12); storeU8(0x6D, at: 13); storeU8(0x74, at: 14); storeU8(0x20, at: 15)
            storeU32(16, at: 16)                      // fmt chunk size
            storeU16(1, at: 20)                       // PCM
            storeU16(1, at: 22)                       // mono
            storeU32(UInt32(sampleRate), at: 24)
            storeU32(UInt32(sampleRate * 2), at: 28)  // byte rate
            storeU16(2, at: 32)                       // block align
            storeU16(16, at: 34)                      // bits per sample
            // "data"
            storeU8(0x64, at: 36); storeU8(0x61, at: 37); storeU8(0x74, at: 38); storeU8(0x61, at: 39)
            storeU32(UInt32(dataBytes), at: 40)

            var scale = Float(Int16.max)
            samples.withUnsafeBufferPointer { src in
                guard let srcBase = src.baseAddress, !src.isEmpty else { return }
                #if canImport(Accelerate) && _endian(little)
                var lo: Float = -1
                var hi: Float = 1
                let chunkSize = 4_096
                var scratch = [Float](repeating: 0, count: min(chunkSize, src.count))
                guard let dstBase = raw.baseAddress?.advanced(by: 44).bindMemory(to: Int16.self, capacity: src.count) else { return }
                scratch.withUnsafeMutableBufferPointer { buf in
                    guard let work = buf.baseAddress else { return }
                    var offset = 0
                    while offset < src.count {
                        let count = min(chunkSize, src.count - offset)
                        let n = vDSP_Length(count)
                        vDSP_vclip(srcBase.advanced(by: offset), 1, &lo, &hi, work, 1, n)
                        vDSP_vsmul(work, 1, &scale, work, 1, n)
                        vDSP_vfixr16(work, 1, dstBase.advanced(by: offset), 1, n)
                        offset += count
                    }
                }
                #else
                for i in 0..<src.count {
                    let sample = Int16((max(-1, min(1, srcBase[i])) * scale).rounded()).littleEndian
                    raw.storeBytes(of: sample, toByteOffset: 44 &+ (i &* 2), as: Int16.self)
                }
                #endif
            }
        }
        return out
    }

    /// Encodes mono float samples (-1...1, clipped) as raw little-endian 16-bit PCM
    /// (without a WAV header) for live streaming and audio front-end processing.
    public static func encodePCM16(_ samples: ArraySlice<Float>) -> Data {
        guard !samples.isEmpty else { return Data() }
        var out = Data(count: samples.count * 2)
        out.withUnsafeMutableBytes { raw in
            guard let dst = raw.bindMemory(to: Int16.self).baseAddress else { return }
            for (i, sample) in samples.enumerated() {
                dst[i] = pcm16(sample)
            }
        }
        return out
    }

    /// Decodes raw little-endian 16-bit mono PCM back to normalized float samples (-1...1).
    public static func decodePCM16(_ data: Data) -> [Float] {
        let count = data.count / 2
        guard count > 0 else { return [] }
        return data.withUnsafeBytes { raw in
            let src = raw.bindMemory(to: Int16.self)
            var out = [Float](repeating: 0, count: count)
            for i in 0..<count {
                out[i] = Float(Int16(littleEndian: src[i])) / 32768.0
            }
            return out
        }
    }

    static func pcm16(_ sample: Float) -> Int16 { Int16((max(-1, min(1, sample)) * Float(Int16.max)).rounded()).littleEndian }
}
