import ApplicationServices
import CoreGraphics
import Foundation
import VoxtNewHelperKit

/// screen.follow: what a process that works on the screen holds down, so
/// that it can be released when that process is gone.
final class InputFollow: @unchecked Sendable {
    private let queue = DispatchQueue(label: "voxtnew.screen.follow", qos: .userInitiated)
    // On queue.
    private var tap: PassingTap?
    private var followed: Followed?

    /// Follows p.pid, or ends that and releases what it still holds, in the
    /// order of the calls.
    func set(_ p: ScreenFollowParams, answer: @escaping @Sendable (Result<ScreenFollowResult, RPCError>) -> Void) {
        queue.async { [self] in
            guard p.on else {
                guard let ended = followed, ended.pid == p.pid else { return answer(.success(ScreenFollowResult(released: 0))) }
                tap?.stop()
                (tap, followed) = (nil, nil)
                let release = ended.release
                Self.post(release)
                return answer(.success(ScreenFollowResult(released: release.count)))
            }
            guard AXIsProcessTrusted() else {
                return answer(.failure(RPCError.denied(PermissionName.accessibility, "Voxt may not use Accessibility")))
            }
            tap?.stop()
            let new = Followed(pid: p.pid)
            let newTap = PassingTap(mask: HeldInput.watched, name: "voxtnew.screen.follow", handle: new.see, missed: {})
            guard newTap.run() else {
                (tap, followed) = (nil, nil)
                return answer(.failure(RPCError(Code.internal, "macOS did not let Voxt watch the keyboard and the mouse; check Accessibility and Input Monitoring")))
            }
            (tap, followed) = (newTap, new)
            answer(.success(ScreenFollowResult(released: 0)))
        }
    }

    private static func post(_ release: HeldInput.Release) {
        var events = release.keys.map { CGEvent(keyboardEventSource: nil, virtualKey: $0, keyDown: false) }
        if release.button, let place = CGEvent(source: nil)?.location {
            events.append(CGEvent(mouseEventSource: nil, mouseType: .leftMouseUp, mouseCursorPosition: place, mouseButton: .left))
        }
        for event in events.compactMap(\.self) {
            event.flags = release.flags
            event.setIntegerValueField(.eventSourceUserData, value: InjectedEvent.marker)
            event.post(tap: .cghidEventTap)
        }
    }
}

private final class Followed: @unchecked Sendable {
    let pid: Int
    private let lock = NSLock()
    private var held: HeldInput

    init(pid: Int) {
        self.pid = pid
        held = HeldInput(pid: pid)
    }

    var release: HeldInput.Release { lock.withLock { held.release } }

    func see(_ type: CGEventType, _ event: CGEvent) {
        lock.withLock {
            held.see(type, source: Int(event.getIntegerValueField(.eventSourceUnixProcessID)),
                     keyCode: UInt16(truncatingIfNeeded: event.getIntegerValueField(.keyboardEventKeycode)), flags: event.flags)
        }
    }
}
