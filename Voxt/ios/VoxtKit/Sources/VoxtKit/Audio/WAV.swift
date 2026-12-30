import Accelerate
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

            samples.withUnsafeBufferPointer { src in
                guard let base = src.baseAddress, let dstBase = raw.baseAddress else { return }
                writePCM16(src: base, count: src.count, into: dstBase.advanced(by: 44))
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
            guard let dstBase = raw.baseAddress else { return }
            samples.withUnsafeBufferPointer { src in
                guard let base = src.baseAddress else { return }
                writePCM16(src: base, count: src.count, into: dstBase)
            }
        }
        return out
    }

    /// Vectorized chunked float-to-PCM16 encoder (`64 KB` float + `32 KB` Int16 scratch buffers
    /// keep peak memory tiny for the iOS Keyboard Extension while accelerating 60s encode via vDSP).
    private static func writePCM16(src: UnsafePointer<Float>, count: Int, into dst: UnsafeMutableRawPointer) {
        guard count > 0 else { return }
        let chunkSize = 16_384
        var low: Float = -1.0
        var high: Float = 1.0
        var scale: Float = Float(Int16.max)
        var scratchFloat = [Float](repeating: 0, count: min(chunkSize, count))
        var scratchInt16 = [Int16](repeating: 0, count: min(chunkSize, count))

        scratchFloat.withUnsafeMutableBufferPointer { fBuf in
            scratchInt16.withUnsafeMutableBufferPointer { iBuf in
                guard let fPtr = fBuf.baseAddress, let iPtr = iBuf.baseAddress else { return }
                var offset = 0
                while offset < count {
                    let n = min(chunkSize, count - offset)
                    let vn = vDSP_Length(n)
                    vDSP_vclip(src.advanced(by: offset), 1, &low, &high, fPtr, 1, vn)
                    vDSP_vsmul(fPtr, 1, &scale, fPtr, 1, vn)
                    vDSP_vfixr16(fPtr, 1, iPtr, 1, vn)
                    #if _endian(big)
                    for k in 0..<n {
                        iPtr[k] = iPtr[k].littleEndian
                    }
                    #endif
                    dst.advanced(by: offset &* 2).copyMemory(from: iPtr, byteCount: n &* 2)
                    offset += n
                }
            }
        }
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
