import Foundation

/// Reads protocol lines from the helper's stdout pipe.
final class LineReader: @unchecked Sendable {
    private let handle: FileHandle // retained: the pipe's read end
    private let lock = NSLock()
    private var buffer = Data()
    private let sem = DispatchSemaphore(value: 0)

    init(_ handle: FileHandle) {
        self.handle = handle
        handle.readabilityHandler = { [weak self] h in
            let data = h.availableData
            guard !data.isEmpty, let self else { return }
            self.lock.withLock { self.buffer.append(data) }
            self.sem.signal()
        }
    }

    /// The next line without its newline; nil when none came in time.
    func next(timeout: Double = 2) -> Data? {
        let deadline = Date().addingTimeInterval(timeout)
        while true {
            if let line = lock.withLock({ () -> Data? in
                guard let i = buffer.firstIndex(of: 0x0A) else { return nil }
                defer { buffer.removeSubrange(...i) }
                return buffer.subdata(in: buffer.startIndex..<i)
            }) { return line }
            let left = deadline.timeIntervalSinceNow
            guard left > 0, sem.wait(timeout: .now() + left) == .success else { return nil }
        }
    }
}
