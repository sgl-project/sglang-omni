import ApplicationServices
import CoreGraphics
import Foundation
import VoxtNewHelperKit

/// An event tap on a thread of its own. It passes every event on
/// unchanged.
final class PassingTap: @unchecked Sendable {
    private let mask: CGEventMask
    private let name: String
    private let handle: @Sendable (CGEventType, CGEvent) -> Void
    private let missed: @Sendable () -> Void
    private let lock = NSLock()
    // Under lock.
    private var port: CFMachPort?
    private var loop: CFRunLoop?
    private var stopped = false
    private var trust: TrustWatch?

    /// handle runs in the user's input path; missed runs after macOS had
    /// disabled the tap for a moment.
    init(mask: CGEventMask, name: String, handle: @escaping @Sendable (CGEventType, CGEvent) -> Void, missed: @escaping @Sendable () -> Void) {
        self.mask = mask
        self.name = name
        self.handle = handle
        self.missed = missed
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
        thread.name = name
        thread.qualityOfService = .userInteractive
        thread.start()
        guard ready.wait(timeout: .now() + 1) == .success, lock.withLock({ port != nil }) else {
            stop()
            return false
        }
        // Note (Jiaxin Deng): events wait for this tap, so one that macOS no longer trusts must not stay.
        let trust = TrustWatch(lost: { [weak self] in self?.stop() })
        lock.withLock { self.trust = trust }
        return true
    }

    /// A disabled tap that kept every requested event, or nil: macOS can
    /// strip the keyboard's (EventTapValidation).
    private func create() -> CFMachPort? {
        let callback: CGEventTapCallBack = { _, type, event, user in
            if let user { Unmanaged<PassingTap>.fromOpaque(user).takeUnretainedValue().arrived(type, event) }
            return Unmanaged.passUnretained(event)
        }
        guard let before = EventTapValidation.currentTaps(),
              // Note (Jiaxin Deng): at the tail, after the hotkey tap, so a shortcut to Voxt that it swallows never arrives here.
              let p = CGEvent.tapCreate(tap: .cgSessionEventTap, place: .tailAppendEventTap, options: .defaultTap,
                                        eventsOfInterest: mask, callback: callback,
                                        userInfo: Unmanaged.passUnretained(self).toOpaque()) else { return nil }
        CGEvent.tapEnable(tap: p, enable: false)
        guard let now = EventTapValidation.currentTaps(),
              EventTapValidation.newTapHasRequiredEvents(eventMask: mask, location: .cgSessionEventTap,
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
            defer { port = nil; loop = nil; trust = nil }
            return (port, loop)
        }
        if let p {
            CGEvent.tapEnable(tap: p, enable: false)
            CFMachPortInvalidate(p)
        }
        if let l { CFRunLoopStop(l) }
    }

    private func arrived(_ type: CGEventType, _ event: CGEvent) {
        if type == .tapDisabledByTimeout || type == .tapDisabledByUserInput {
            if let p = lock.withLock({ port }), AXIsProcessTrusted() {
                CGEvent.tapEnable(tap: p, enable: true)
                missed()
            }
            return
        }
        handle(type, event)
    }
}

/// Calls lost once, when Accessibility is taken away. It ends with its last
/// reference.
final class TrustWatch: Sendable {
    private let timer: DispatchSourceTimer

    init(every: DispatchTimeInterval = .seconds(2), trusted: @escaping @Sendable () -> Bool = { AXIsProcessTrusted() },
         lost: @escaping @Sendable () -> Void) {
        let timer = DispatchSource.makeTimerSource(queue: .global())
        timer.schedule(deadline: .now() + every, repeating: every)
        timer.setEventHandler { [weak timer] in
            guard let timer, !timer.isCancelled, !trusted() else { return }
            timer.cancel()
            lost()
        }
        self.timer = timer
        timer.resume()
    }

    deinit { timer.cancel() }
}
