import AudioToolbox
import Foundation

/// Zero-dependency Apple AudioToolbox hardware AAC `.m4a` encoder for long batch ASR uploads.
///
/// Streams 16 kHz mono PCM16 into a 32 kbps AAC-LC `.m4a` container in 64 KB chunks
/// (producing ~7.5x–8x smaller payloads than uncompressed WAV with negligible memory overhead
/// inside the 50 MB iOS Keyboard Extension). Safely returns `nil` for empty, short (<15s), or
/// unencodable inputs so callers always fall back seamlessly to `.wav`.
public enum AudioCompressor {
    public static let defaultSampleRate: Double = 16_000
    public static let defaultMinDurationSeconds: Double = 15.0
    public static let defaultMinPCMBytes: Int = 480_000 // 15s @ 16 kHz mono PCM16
    public static let defaultBitRate: UInt32 = 32_000
    private static let chunkBytes = 65_536 // 64 KB = 32,768 mono PCM16 frames

    public static func compressPCM16ToM4A(
        pcm16: Data,
        sampleRate: Double = defaultSampleRate,
        minDurationSeconds: Double = defaultMinDurationSeconds,
        bitRate: UInt32 = defaultBitRate
    ) -> Data? {
        let tempURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("voxt-aac-\(UUID().uuidString).m4a")
        defer { try? FileManager.default.removeItem(at: tempURL) }
        guard compressPCM16ToM4AFile(
            pcm16: pcm16,
            to: tempURL,
            sampleRate: sampleRate,
            minDurationSeconds: minDurationSeconds,
            bitRate: bitRate
        ) else {
            return nil
        }
        return try? Data(contentsOf: tempURL)
    }

    /// Streams 16 kHz mono PCM16 directly to `destinationURL` as an AAC-LC `.m4a` file without
    /// reading the finished container back into memory. Removes any partial file on failure.
    public static func compressPCM16ToM4AFile(
        pcm16: Data,
        to destinationURL: URL,
        sampleRate: Double = defaultSampleRate,
        minDurationSeconds: Double = defaultMinDurationSeconds,
        bitRate: UInt32 = defaultBitRate
    ) -> Bool {
        guard sampleRate > 0 else { return false }
        let usableBytes = pcm16.count & ~1
        let minBytes = max(2, Int((minDurationSeconds * sampleRate).rounded()) * 2)
        guard usableBytes >= minBytes else { return false }

        var succeeded = false
        defer {
            if !succeeded {
                try? FileManager.default.removeItem(at: destinationURL)
            }
        }

        var outputASBD = AudioStreamBasicDescription(
            mSampleRate: sampleRate,
            mFormatID: kAudioFormatMPEG4AAC,
            mFormatFlags: UInt32(MPEG4ObjectID.AAC_LC.rawValue),
            mBytesPerPacket: 0,
            mFramesPerPacket: 1024,
            mBytesPerFrame: 0,
            mChannelsPerFrame: 1,
            mBitsPerChannel: 0,
            mReserved: 0
        )

        var clientASBD = AudioStreamBasicDescription(
            mSampleRate: sampleRate,
            mFormatID: kAudioFormatLinearPCM,
            mFormatFlags: kLinearPCMFormatFlagIsSignedInteger | kLinearPCMFormatFlagIsPacked,
            mBytesPerPacket: 2,
            mFramesPerPacket: 1,
            mBytesPerFrame: 2,
            mChannelsPerFrame: 1,
            mBitsPerChannel: 16,
            mReserved: 0
        )

        var extFileRef: ExtAudioFileRef?
        let createStatus = ExtAudioFileCreateWithURL(
            destinationURL as CFURL,
            kAudioFileM4AType,
            &outputASBD,
            nil,
            AudioFileFlags.eraseFile.rawValue,
            &extFileRef
        )
        guard createStatus == noErr, let extFile = extFileRef else {
            return false
        }

        var disposed = false
        defer {
            if !disposed {
                ExtAudioFileDispose(extFile)
            }
        }

        let clientFormatStatus = ExtAudioFileSetProperty(
            extFile,
            kExtAudioFileProperty_ClientDataFormat,
            UInt32(MemoryLayout<AudioStreamBasicDescription>.size),
            &clientASBD
        )
        guard clientFormatStatus == noErr else {
            return false
        }

        // Configure 32 kbps target AAC bitrate on the underlying AudioConverter when supported.
        var converterRef: AudioConverterRef?
        var converterSize = UInt32(MemoryLayout<AudioConverterRef?>.size)
        if ExtAudioFileGetProperty(
            extFile,
            kExtAudioFileProperty_AudioConverter,
            &converterSize,
            &converterRef
        ) == noErr, let converter = converterRef {
            var targetBitRate = bitRate
            if AudioConverterSetProperty(
                converter,
                kAudioConverterEncodeBitRate,
                UInt32(MemoryLayout<UInt32>.size),
                &targetBitRate
            ) == noErr {
                // Re-sync ExtAudioFile converter config so the updated bitrate cookie is written.
                var nullConfig: UnsafeRawPointer? = nil
                _ = ExtAudioFileSetProperty(
                    extFile,
                    kExtAudioFileProperty_ConverterConfig,
                    UInt32(MemoryLayout<UnsafeRawPointer?>.size),
                    &nullConfig
                )
            }
        }

        // Stream-write PCM16 in 64 KB chunks to keep peak memory tiny inside the keyboard extension.
        let writeOK: Bool = pcm16.withUnsafeBytes { rawBuffer in
            guard let baseAddress = rawBuffer.baseAddress else { return false }
            var offset = 0
            while offset < usableBytes {
                let bytesThisChunk = min(chunkBytes, usableBytes - offset)
                let frameCount = UInt32(bytesThisChunk / 2)
                var bufferList = AudioBufferList(
                    mNumberBuffers: 1,
                    mBuffers: AudioBuffer(
                        mNumberChannels: 1,
                        mDataByteSize: UInt32(bytesThisChunk),
                        mData: UnsafeMutableRawPointer(mutating: baseAddress.advanced(by: offset))
                    )
                )
                let status = ExtAudioFileWrite(extFile, frameCount, &bufferList)
                if status != noErr {
                    return false
                }
                offset += bytesThisChunk
            }
            return true
        }
        guard writeOK else { return false }

        // Flush AAC frames and finalize the MP4 `moov` atom before validating on disk.
        disposed = true
        guard ExtAudioFileDispose(extFile) == noErr else {
            return false
        }

        guard let size = (try? destinationURL.resourceValues(forKeys: [.fileSizeKey]))?.fileSize,
              size >= 12,
              size < usableBytes,
              let handle = try? FileHandle(forReadingFrom: destinationURL) else {
            return false
        }
        defer { try? handle.close() }
        guard let header = try? handle.read(upToCount: 8),
              header.count == 8,
              header[4] == 0x66, header[5] == 0x74, header[6] == 0x79, header[7] == 0x70 else {
            return false
        }
        succeeded = true
        return true
    }

    /// Bit-exact **Apple Lossless (ALAC)** `.m4a` encoder for on-demand debug exports.
    ///
    /// Preserves 100% of raw 16 kHz mono PCM16 samples with zero acoustic loss (ideal for
    /// diagnosing clipping, mic floor, and GTCRN denoising) while shrinking WAV size ~1.8x–2.5x.
    /// Returns `nil` if input is empty, shorter than `minDurationSeconds`, or larger than raw PCM16.
    public static func compressPCM16ToALAC(
        pcm16: Data,
        sampleRate: Double = defaultSampleRate,
        minDurationSeconds: Double = 0.5
    ) -> Data? {
        guard sampleRate > 0 else { return nil }
        let usableBytes = pcm16.count & ~1
        let minBytes = max(2, Int((minDurationSeconds * sampleRate).rounded()) * 2)
        guard usableBytes >= minBytes else { return nil }

        let tempURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("voxt-alac-\(UUID().uuidString).m4a")
        defer { try? FileManager.default.removeItem(at: tempURL) }

        var outputASBD = AudioStreamBasicDescription(
            mSampleRate: sampleRate,
            mFormatID: kAudioFormatAppleLossless,
            mFormatFlags: UInt32(kAppleLosslessFormatFlag_16BitSourceData),
            mBytesPerPacket: 0,
            mFramesPerPacket: 4096,
            mBytesPerFrame: 0,
            mChannelsPerFrame: 1,
            mBitsPerChannel: 0,
            mReserved: 0
        )

        var clientASBD = AudioStreamBasicDescription(
            mSampleRate: sampleRate,
            mFormatID: kAudioFormatLinearPCM,
            mFormatFlags: kLinearPCMFormatFlagIsSignedInteger | kLinearPCMFormatFlagIsPacked,
            mBytesPerPacket: 2,
            mFramesPerPacket: 1,
            mBytesPerFrame: 2,
            mChannelsPerFrame: 1,
            mBitsPerChannel: 16,
            mReserved: 0
        )

        var extFileRef: ExtAudioFileRef?
        guard ExtAudioFileCreateWithURL(
            tempURL as CFURL,
            kAudioFileM4AType,
            &outputASBD,
            nil,
            AudioFileFlags.eraseFile.rawValue,
            &extFileRef
        ) == noErr, let extFile = extFileRef else {
            return nil
        }

        var disposed = false
        defer {
            if !disposed {
                ExtAudioFileDispose(extFile)
            }
        }

        guard ExtAudioFileSetProperty(
            extFile,
            kExtAudioFileProperty_ClientDataFormat,
            UInt32(MemoryLayout<AudioStreamBasicDescription>.size),
            &clientASBD
        ) == noErr else {
            return nil
        }

        let writeOK: Bool = pcm16.withUnsafeBytes { rawBuffer in
            guard let baseAddress = rawBuffer.baseAddress else { return false }
            var offset = 0
            while offset < usableBytes {
                let bytesThisChunk = min(chunkBytes, usableBytes - offset)
                let frameCount = UInt32(bytesThisChunk / 2)
                var bufferList = AudioBufferList(
                    mNumberBuffers: 1,
                    mBuffers: AudioBuffer(
                        mNumberChannels: 1,
                        mDataByteSize: UInt32(bytesThisChunk),
                        mData: UnsafeMutableRawPointer(mutating: baseAddress.advanced(by: offset))
                    )
                )
                if ExtAudioFileWrite(extFile, frameCount, &bufferList) != noErr {
                    return false
                }
                offset += bytesThisChunk
            }
            return true
        }
        guard writeOK else { return nil }

        disposed = true
        guard ExtAudioFileDispose(extFile) == noErr else { return nil }

        guard let m4a = try? Data(contentsOf: tempURL),
              m4a.count >= 12,
              m4a.count < usableBytes,
              m4a[4] == 0x66, m4a[5] == 0x74, m4a[6] == 0x79, m4a[7] == 0x70 else {
            return nil
        }
        return m4a
    }
}
