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
    private var tap: WatchTap?

    init(out: Writer, gate: PressGate) {
        self.out = out
        self.gate = gate
    }

    /// Whether input would be seen now.
    var alive: Bool { sees?() ?? (lock.withLock { tap })?.alive ?? false }

    /// Stands for a tap in tests; nil in the app.
    var sees: (() -> Bool)?

    /// Starts a new watch or ends it, in the order of the calls; answer
    /// comes once it runs.
    func set(_ p: ScreenWatchParams, answer: @escaping @Sendable (RPCError?) -> Void) {
        queue.async { [self] in
            gate.watch(false)
            let old = lock.withLock { () -> WatchTap? in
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
            let new = WatchTap(gate: gate, out: out, ignore: p.ignore ?? 0)
            guard new.run() else {
                return answer(RPCError(Code.internal, "macOS did not let Voxt watch the keyboard and the mouse; check Accessibility and Input Monitoring"))
            }
            lock.withLock { tap = new }
            gate.watch(true)
            answer(nil)
        }
    }
}

/// One watch's event tap, on a thread of its own. It passes every event on
/// unchanged.
private final class WatchTap: @unchecked Sendable {
    private let gate: PressGate
    private let out: Writer
    private let ignore: Int
    private let lock = NSLock()
    // Under lock.
    private var port: CFMachPort?
    private var loop: CFRunLoop?
    private var stopped = false

    init(gate: PressGate, out: Writer, ignore: Int) {
        self.gate = gate
        self.out = out
        self.ignore = ignore
    }

    var alive: Bool {
        guard let p = lock.withLock({ port }) else { return false }
        return CGEvent.tapIsEnabled(tap: p) && AXIsProcessTrusted()
    }

    /// Whether the tap runs and sees every event of the mask.
    func run() -> Bool {
        let ready = DispatchSemaphore(value: 0)
        // The thread keeps the tap (refcon) alive until its run loop stops.
        let thread = Thread { [self] in
            guard let p = create() else {
                ready.signal()
                return
            }
            let l = CFRunLoopGetCurrent()
            CFRunLoopAddSource(l, CFMachPortCreateRunLoopSource(kCFAllocatorDefault, p, 0), .commonModes)
            let kept = lock.withLock { () -> Bool in
                guard !stopped else { return false } // gave up waiting for it
                port = p
                loop = l
                return true
            }
            guard kept else {
                CFMachPortInvalidate(p)
                ready.signal()
                return
            }
            // Note (Jiaxin Deng): macOS reports create()'s own disabling as tapDisabledByUserInput. Taken here, before the gate
            // watches, it does not count as the user's input and end the request.
            CFRunLoopRunInMode(.defaultMode, 0, false)
            CGEvent.tapEnable(tap: p, enable: true)
            ready.signal()
            CFRunLoopRun()
        }
        thread.name = "voxtnew.screen.watch"
        thread.qualityOfService = .userInteractive
        thread.start()
        guard ready.wait(timeout: .now() + 1) == .success, lock.withLock({ port != nil }) else {
            stop()
            return false
        }
        return true
    }

    /// A disabled tap that kept every requested event, or nil: macOS can
    /// strip the keyboard's (EventTapValidation).
    private func create() -> CFMachPort? {
        let callback: CGEventTapCallBack = { _, type, event, user in
            if let user { Unmanaged<WatchTap>.fromOpaque(user).takeUnretainedValue().handle(type, event) }
            return Unmanaged.passUnretained(event)
        }
        guard let before = EventTapValidation.currentTaps(),
              // Note (Jiaxin Deng): at the tail, after the hotkey tap, so a shortcut to Voxt that it swallows never arrives here.
              let p = CGEvent.tapCreate(tap: .cgSessionEventTap, place: .tailAppendEventTap, options: .defaultTap,
                                        eventsOfInterest: PressRules.watched, callback: callback,
                                        userInfo: Unmanaged.passUnretained(self).toOpaque()) else { return nil }
        CGEvent.tapEnable(tap: p, enable: false)
        guard let now = EventTapValidation.currentTaps(),
              EventTapValidation.newTapHasRequiredEvents(eventMask: PressRules.watched, location: .cgSessionEventTap,
                                                         processIdentifier: ProcessInfo.processInfo.processIdentifier,
                                                         previousTapIDs: Set(before.map(\.eventTapID)), installedTaps: now) else {
            CFMachPortInvalidate(p)
            return nil
        }
        return p
    }

    func stop() {
        let (p, l): (CFMachPort?, CFRunLoop?) = lock.withLock {
            stopped = true
            defer { port = nil; loop = nil }
            return (port, loop)
        }
        if let p {
            CGEvent.tapEnable(tap: p, enable: false)
            CFMachPortInvalidate(p)
        }
        if let l { CFRunLoopStop(l) }
    }

    /// In the user's input path: it does nothing after a watch's first input.
    private func handle(_ type: CGEventType, _ event: CGEvent) {
        if type == .tapDisabledByTimeout || type == .tapDisabledByUserInput {
            // Input may have passed unseen.
            if let p = lock.withLock({ port }) {
                CGEvent.tapEnable(tap: p, enable: true)
                userInput()
            }
            return
        }
        guard gate.waiting,
              PressRules.counts(type, userData: event.getIntegerValueField(.eventSourceUserData),
                                keyCode: UInt16(truncatingIfNeeded: event.getIntegerValueField(.keyboardEventKeycode)),
                                targetPid: Int(event.getIntegerValueField(.eventTargetUnixProcessID)),
                                momentum: event.getIntegerValueField(.scrollWheelEventMomentumPhase), ignore: ignore,
                                owner: { WindowAt.pid(event.location) }) else { return }
        userInput()
    }

    private func userInput() {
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
