import AppKit
import ApplicationServices
import CoreGraphics
import Foundation
import VoxtNewHelperKit

/// screen.watch: tells the user's own input to the gate, which then lets
/// no press through, and once per watch to the app (screen.userInput).
/// PressRules.counts says which events are the user's.
final class InputWatch: @unchecked Sendable {
    private let out: Writer
    private let gate: PressGate
    private let queue = DispatchQueue(label: "voxtnew.screen.watch", qos: .userInteractive)
    private let lock = NSLock()
    private var tap: PassingTap?

    init(out: Writer, gate: PressGate) {
        self.out = out
        self.gate = gate
    }

    /// Whether input would be seen now.
    var alive: Bool { (lock.withLock { tap })?.alive ?? false }

    /// Starts a new watch or ends it, in the order of the calls; answer
    /// comes once it runs.
    func set(_ p: ScreenWatchParams, answer: @escaping @Sendable (RPCError?) -> Void) {
        queue.async { [self] in
            gate.watch(false)
            let old = lock.withLock { () -> PassingTap? in
                defer { tap = nil }
                return tap
            }
            old?.stop()
            guard p.on else { return answer(nil) }
            guard AXIsProcessTrusted() else {
                return answer(RPCError.denied(PermissionName.accessibility, "Voxt may not use Accessibility"))
            }
            // Without AppKit loaded, WindowAt finds no window.
            onMainSync { _ = NSApplication.shared }
            let input = WatchedInput(gate: gate, out: out, ignore: p.ignore ?? 0)
            // Input may pass unseen while macOS has the tap disabled.
            let new = PassingTap(mask: PressRules.watched, name: "voxtnew.screen.watch", handle: input.handle, missed: input.userInput)
            guard new.run() else {
                return answer(RPCError(Code.internal, "macOS did not let Voxt watch the keyboard and the mouse; check Accessibility and Input Monitoring"))
            }
            lock.withLock { tap = new }
            gate.watch(true)
            answer(nil)
        }
    }
}

/// One watch: tells the gate and the app of the user's input among the
/// events of its tap.
private final class WatchedInput: Sendable {
    private let gate: PressGate
    private let out: Writer
    private let ignore: Int

    init(gate: PressGate, out: Writer, ignore: Int) {
        self.gate = gate
        self.out = out
        self.ignore = ignore
    }

    /// In the user's input path: it does nothing after a watch's first input.
    func handle(_ type: CGEventType, _ event: CGEvent) {
        guard gate.waiting,
              PressRules.counts(type, userData: event.getIntegerValueField(.eventSourceUserData),
                                keyCode: UInt16(truncatingIfNeeded: event.getIntegerValueField(.keyboardEventKeycode)),
                                targetPid: Int(event.getIntegerValueField(.eventTargetUnixProcessID)),
                                momentum: event.getIntegerValueField(.scrollWheelEventMomentumPhase), ignore: ignore,
                                owner: { WindowAt.pid(event.location) }) else { return }
        userInput()
    }

    func userInput() {
        guard gate.userInput() else { return }
        DispatchQueue.global(qos: .userInteractive).async { [out] in out.notify(Method.screenUserInput, Empty()) }
    }
}

/// Whose window takes a click at a point; windows that let clicks through
/// do not count.
enum WindowAt {
    private typealias NumberAtPoint = @convention(c) (AnyClass, Selector, NSPoint, Int) -> Int

    /// nil when no window does. The point is in global (Quartz) points.
    ///
    // Note (Jiaxin Deng): Swift allows this class method only on the main thread, which a paste can hold up for a second;
    // it answers on any thread, as SGLive's Python driver uses it, so it is called through the runtime.
    static func pid(_ point: CGPoint) -> Int? {
        let selector = NSSelectorFromString("windowNumberAtPoint:belowWindowWithWindowNumber:")
        guard let method = class_getClassMethod(NSWindow.self, selector) else { return nil }
        let numberAt = unsafeBitCast(method_getImplementation(method), to: NumberAtPoint.self)
        // AppKit counts from the bottom of the main display.
        let top = CGDisplayBounds(CGMainDisplayID()).height
        let number = numberAt(NSWindow.self, selector, NSPoint(x: point.x, y: top - point.y), 0)
        guard number > 0, let id = CGWindowID(exactly: number),
              let windows = CGWindowListCopyWindowInfo(.optionIncludingWindow, id) as? [[String: Any]] else { return nil }
        return (windows.first?[kCGWindowOwnerPID as String] as? NSNumber)?.intValue
    }
}
