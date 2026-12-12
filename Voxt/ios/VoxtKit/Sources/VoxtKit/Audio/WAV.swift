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
        var out = Data(capacity: 44 + dataBytes)
        out.append(contentsOf: Array("RIFF".utf8))
        out.append(le32(UInt32(36 + dataBytes)))
        out.append(contentsOf: Array("WAVEfmt ".utf8))
        out.append(le32(16))                       // fmt chunk size
        out.append(le16(1))                        // PCM
        out.append(le16(1))                        // mono
        out.append(le32(UInt32(sampleRate)))
        out.append(le32(UInt32(sampleRate * 2)))   // byte rate
        out.append(le16(2))                        // block align
        out.append(le16(16))                       // bits per sample
        out.append(contentsOf: Array("data".utf8))
        out.append(le32(UInt32(dataBytes)))
        let pcm = samples.map(pcm16)
        pcm.withUnsafeBytes { out.append(contentsOf: $0) }
        return out
    }

    /// Encodes mono float samples (-1...1, clipped) as raw little-endian 16-bit PCM.
    public static func encodePCM16(_ samples: ArraySlice<Float>) -> Data {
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

    private static func le16(_ v: UInt16) -> Data { withUnsafeBytes(of: v.littleEndian) { Data($0) } }
    private static func le32(_ v: UInt32) -> Data { withUnsafeBytes(of: v.littleEndian) { Data($0) } }
}
