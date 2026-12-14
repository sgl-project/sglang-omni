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

            let scale = Float(Int16.max)
            samples.withUnsafeBufferPointer { src in
                for i in 0..<src.count {
                    let sample = Int16((max(-1, min(1, src[i])) * scale).rounded()).littleEndian
                    raw.storeBytes(of: sample, toByteOffset: 44 &+ (i &* 2), as: Int16.self)
                }
            }
        }
        return out
    }

    /// Mono float samples (-1...1, clipped) as raw 16-bit little-endian signed PCM bytes
    /// (without a WAV header) for live streaming speech recognition.
    public static func encodePCM16(_ samples: ArraySlice<Float>) -> Data {
        guard !samples.isEmpty else { return Data() }
        var out = Data(count: samples.count * 2)
        out.withUnsafeMutableBytes { raw in
            let scale = Float(Int16.max)
            var offset = 0
            for sample in samples {
                let clamped = max(-1, min(1, sample))
                let pcm = Int16((clamped * scale).rounded()).littleEndian
                raw.storeBytes(of: pcm, toByteOffset: offset, as: Int16.self)
                offset &+= 2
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
