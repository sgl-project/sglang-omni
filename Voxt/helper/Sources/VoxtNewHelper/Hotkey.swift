import ApplicationServices
import VoxtNewHelperKit
import CoreGraphics
import Foundation

// The global hotkey event tap. A modifying (.defaultTap) session tap:
// Accessibility lets the helper create it (checked against VoxtNew.app,
// the helper's responsible process), but macOS may still strip the
// unauthorized keyboard events from a created tap, so the granted event
// mask is read back and verified before the tap counts as installed
// (EventTapValidation, Voxt's #2996). It runs on its own thread with its
// own run loop; the callback decides synchronously, with the recognizer,
// whether to swallow the event, and queues hotkey.event notifications,
// each with the app in front (the session's context snapshot).
//
// Without Accessibility, or with a tap that lost keyboard events, the tap
// is not installed: it retries every 2 s and sends hotkey.state once in
// (no restart needed after the user grants it). Accessibility taken away
// removes the tap, and it retries again.
//
// Events VoxtNew posts itself (⌘V, ⌘C, Return) carry InjectedEvent.marker
// ("VOXT") in eventSourceUserData and pass untouched, as do SGLive's
// ("SGLive"); other apps' posted events (Auralink's "AURA") are judged as
// typing.

final class HotkeyTap: @unchecked Sendable {
    let out: Writer
    let front: FrontApps
    private let lock = NSLock()
    private var recognizer = HotkeyRecognizer(config: HotkeyConfig(bindings: []))
    private let configureCoordinator = HotkeyConfigureCoordinator()
    private var tap: CFMachPort?
    private var runLoop: CFRunLoop?
    private var timer: CFRunLoopTimer?
    private var retry: DispatchSourceTimer?
    /// hotkey.pause: while a shortcut is recorded, nothing fires. It is the
    /// gate, not the tap's state: it holds over a tap made anew.
    private var gate = HotkeyPause()
    private var events = 0
    private var disabledByTimeout = 0
    private var maxCallbackMicros: Double = 0
    private var lastError: String?
    /// hotkey.event goes out in order, off the tap's thread.
    private let sendQueue = DispatchQueue(label: "voxtnew.hotkey.send", qos: .userInteractive)

    init(out: Writer, front: FrontApps) {
        self.out = out
        self.front = front
    }

    func configure(_ p: HotkeyConfigureParams) -> HotkeyStatus {
        configureCoordinator.configure(p) { current in
            // A sequence is authoritative; generation orders legacy requests
            // without one and never vetoes a newer sequence.
            let generation = current.sequence == nil ? current.generation ?? 0 : lock.withLock { max(recognizer.config.generation, current.generation ?? 0) }
            let c = HotkeyConfig(bindings: current.bindings, doubleTapMs: current.doubleTapMs ?? systemDoubleClickMs(),
                                 longPressMs: current.longPressMs ?? 300, tapMaxMs: current.tapMaxMs ?? 1500,
                                 swallowFn: current.swallowFn ?? false, active: current.active ?? false, cancel: current.cancel,
                                 generation: generation)
            // Requests run on their own tasks, so they can land out of order;
            // a configuration older than the one in effect changes nothing.
            guard lock.withLock({ recognizer.configure(c) }) else { return }
            if current.bindings.isEmpty && current.cancel == nil {
                uninstall()
            } else if lock.withLock({ tap == nil && retry == nil }) {
                if let installTap { installTap() } else { install() }
            }
        }
        return status()
    }

    /// hotkey.pause: while paused every event passes and none fires,
    /// whichever tap macOS asks first. Resuming waits until no key, modifier
    /// or button is down: what ended the recording starts nothing.
    func pause(_ p: HotkeyPauseParams) {
        let (changed, waits): (Bool, Int?) = lock.withLock {
            guard gate.apply(p) else { return (false, nil) }
            recognizer.reset()
            return (true, p.paused ? nil : gate.turn)
        }
        if changed { armTimer(nil) }
        if let waits { resumeWhenReleased(waits, tries: 0) }
    }

    private func resumeWhenReleased(_ turn: Int, tries: Int) {
        // A key macOS says is down for 10 s is one whose release it lost.
        let clear = tries >= 500 || !keysHeld()
        let again = lock.withLock { () -> Bool in
            guard gate.turn == turn else { return false } // paused again, or resumed anew
            guard clear else { return true }
            gate.resume(turn)
            recognizer.reset()
            return false
        }
        if again {
            DispatchQueue.global(qos: .userInteractive).asyncAfter(deadline: .now() + .milliseconds(20)) { [weak self] in
                self?.resumeWhenReleased(turn, tries: tries + 1)
            }
        }
    }

    /// Whether a key, modifier or mouse button is physically down (the
    /// recording's tap swallows key downs, which the session never sees);
    /// tests replace it.
    var keysHeld: () -> Bool = {
        let state = CGEventSourceStateID.hidSystemState
        let mods: CGEventFlags = [.maskShift, .maskControl, .maskAlternate, .maskCommand, .maskSecondaryFn]
        if !CGEventSource.flagsState(state).intersection(mods).isEmpty { return true }
        // 57 is Caps Lock, whose lock is no key held.
        if (0..<128).contains(where: { $0 != 57 && CGEventSource.keyState(state, key: CGKeyCode($0)) }) { return true }
        return (2..<32).contains { n in CGMouseButton(rawValue: UInt32(n)).map { CGEventSource.buttonState(state, button: $0) } ?? false }
    }

    func status() -> HotkeyStatus {
        lock.withLock {
            HotkeyStatus(installed: tap != nil, accessibility: AXIsProcessTrusted(), bindings: recognizer.config.bindings.count,
                         events: events, disabledByTimeout: disabledByTimeout, missedEvents: recognizer.missedEvents,
                         maxCallbackMicros: (maxCallbackMicros * 10).rounded() / 10, error: lastError)
        }
    }

    /// Creates the tap on its thread and verifies its granted events;
    /// without Accessibility, or with stripped keyboard events, it retries.
    private func install() {
        let ready = DispatchSemaphore(value: 0)
        let thread = Thread { [self] in
            let callback: CGEventTapCallBack = { _, type, event, refcon in
                guard let refcon else { return Unmanaged.passUnretained(event) }
                let me = Unmanaged<HotkeyTap>.fromOpaque(refcon).takeUnretainedValue()
                return me.handle(type, event) ? nil : Unmanaged.passUnretained(event)
            }
            guard let port = createVerifiedTap(mask: HotkeyTapEvents.mask, callback: callback) else {
                ready.signal()
                scheduleRetry()
                return
            }
            let source = CFMachPortCreateRunLoopSource(kCFAllocatorDefault, port, 0)
            let loop = CFRunLoopGetCurrent()!
            CFRunLoopAddSource(loop, source, .commonModes)
            CGEvent.tapEnable(tap: port, enable: true)
            let wasRetrying = lock.withLock { () -> Bool in
                tap = port
                runLoop = loop
                lastError = nil
                defer { retry = nil }
                return retry != nil
            }
            ready.signal()
            if wasRetrying { out.notify(Method.hotkeyState, status()) }
            watchTrust()
            CFRunLoopRun()
        }
        thread.name = "voxtnew.hotkey"
        thread.qualityOfService = .userInteractive
        thread.start()
        _ = ready.wait(timeout: .now() + 1)
    }

    /// Creates the session tap and reads its granted event mask back: macOS
    /// can create a nonnil tap while stripping unauthorized keyboard events
    /// (Voxt's #2996), and a partial tap must not count as installed. The
    /// tap stays disabled until install() enables it, so no callback can
    /// fire before the owner is registered. A refused tap leaves lastError
    /// and the caller retries; the next attempt succeeds once the user
    /// grants the missing authorization.
    private func createVerifiedTap(mask: CGEventMask, callback: CGEventTapCallBack) -> CFMachPort? {
        guard let previousTaps = EventTapValidation.currentTaps() else {
            lock.withLock { lastError = "Cannot inspect the event taps; retrying every 2 s" }
            return nil
        }
        let previousTapIDs = Set(previousTaps.map(\.eventTapID))
        guard let port = CGEvent.tapCreate(tap: .cgSessionEventTap, place: .headInsertEventTap, options: .defaultTap,
                                           eventsOfInterest: mask, callback: callback,
                                           userInfo: Unmanaged.passUnretained(self).toOpaque()) else {
            let trusted = AXIsProcessTrusted()
            lock.withLock {
                lastError = trusted ? "CGEvent.tapCreate failed; retrying every 2 s"
                    : "CGEvent.tapCreate failed: VoxtNew may not use Accessibility; retrying every 2 s"
            }
            return nil
        }
        CGEvent.tapEnable(tap: port, enable: false)
        guard let installedTaps = EventTapValidation.currentTaps(),
              EventTapValidation.newTapHasRequiredEvents(
                  eventMask: mask,
                  location: .cgSessionEventTap,
                  processIdentifier: ProcessInfo.processInfo.processIdentifier,
                  previousTapIDs: previousTapIDs,
                  installedTaps: installedTaps
              ) else {
            CFMachPortInvalidate(port)
            let monitoring = CGPreflightListenEventAccess() ? "on" : "off"
            lock.withLock {
                lastError = "The event tap could not keep every requested event (inputMonitoring=\(monitoring)); check VoxtNew's Input Monitoring authorization in System Settings and relaunch it. Retrying every 2 s"
            }
            return nil
        }
        return port
    }

    private func scheduleRetry() {
        let t = DispatchSource.makeTimerSource(queue: .global())
        t.schedule(deadline: .now() + 2)
        t.setEventHandler { [weak self] in
            guard let self else { return }
            let need = self.lock.withLock { self.tap == nil && !self.recognizer.config.bindings.isEmpty }
            if need {
                self.install()
            } else {
                self.lock.withLock { self.retry = nil }
            }
        }
        lock.withLock { retry = t }
        t.resume()
    }

    /// Every 2 s while installed: Accessibility taken away leaves a tap that
    /// sees nothing; remove it, say so, and wait for it to come back.
    private func watchTrust() {
        let t = DispatchSource.makeTimerSource(queue: .global())
        t.schedule(deadline: .now() + 2, repeating: 2)
        t.setEventHandler { [weak self, weak t] in
            guard let self else { t?.cancel(); return }
            guard self.lock.withLock({ self.tap != nil }) else { t?.cancel(); return }
            if !AXIsProcessTrusted() {
                t?.cancel()
                self.uninstall()
                self.lock.withLock { self.lastError = "Accessibility was turned off; retrying every 2 s" }
                self.out.notify(Method.hotkeyState, self.status())
                self.scheduleRetry()
            }
        }
        t.resume()
    }

    private func uninstall() {
        let (port, loop, r): (CFMachPort?, CFRunLoop?, DispatchSourceTimer?) = lock.withLock {
            defer {
                tap = nil
                runLoop = nil
                retry = nil
                recognizer.reset()
            }
            return (tap, runLoop, retry)
        }
        r?.cancel()
        if let port {
            CGEvent.tapEnable(tap: port, enable: false)
            CFMachPortInvalidate(port)
        }
        if let loop { CFRunLoopStop(loop) }
    }

    /// Runs between a decision and its send: a test lands a configure
    /// there to prove the send keeps the decision's generation. Nil in
    /// the app.
    var decided: (() -> Void)?

    /// Creates the real event tap; tests replace it to run without one.
    var installTap: (() -> Void)?

    /// The tap callback: true swallows the event.
    func handle(_ type: CGEventType, _ event: CGEvent) -> Bool {
        let start = monotonicMs()
        if type == .tapDisabledByTimeout || type == .tapDisabledByUserInput {
            lock.withLock {
                disabledByTimeout += 1
                recognizer.reset()
                if let tap { CGEvent.tapEnable(tap: tap, enable: true) }
            }
            log("event tap was disabled (\(type.rawValue)); enabled again")
            return false
        }
        let injected = InjectedEvent.skipsShortcuts(event.getIntegerValueField(.eventSourceUserData))
        guard let input = HotkeyTapEvents.input(type, event, t: start) else { return false }
        let swallow = decide(input, injected: injected)
        let micros = (monotonicMs() - start) * 1000
        lock.withLock { maxCallbackMicros = max(maxCallbackMicros, micros) }
        return swallow
    }

    /// Runs the recognizer under the lock and sends what fired, with the
    /// generation read in the same lock hold as the decision: a configure
    /// landing between the two cannot mistag the events. True swallows
    /// the input.
    func decide(_ input: KeyInput, injected: Bool = false) -> Bool {
        let (fired, swallow, deadline, generation): ([HotkeyEvent], Bool, Double?, Int) = lock.withLock {
            events += 1
            if injected || gate.paused { return ([], false, nil, recognizer.config.generation) }
            let r = recognizer.handle(input, hasMarkedText: { front.hasMarkedText() })
            return (r.events, r.swallow, recognizer.nextDeadline, recognizer.config.generation)
        }
        decided?()
        send(fired, generation: generation)
        armTimer(deadline)
        return swallow
    }

    /// The one-shot timer's handler: deferred taps and long presses fire
    /// here, with the generation read in the same lock hold as the tick.
    func tick() {
        let (fired, next, generation): ([HotkeyEvent], Double?, Int) = lock.withLock {
            let f = gate.paused ? [] : recognizer.tick(now: monotonicMs())
            return (f, recognizer.nextDeadline, recognizer.config.generation)
        }
        decided?()
        send(fired, generation: generation)
        armTimer(next)
    }

    /// Sends what fired, with the app in front (as cached at this moment);
    /// generation is the configuration the events were decided under, read
    /// with the decision, so a configure landing meanwhile cannot mistag
    /// them.
    private func send(_ fired: [HotkeyEvent], generation: Int) {
        guard !fired.isEmpty else { return }
        let app = front.cached
        sendQueue.async { [out] in
            for e in fired { out.notify(Method.hotkeyEvent, HotkeyEventParams(e, front: app, generation: generation)) }
        }
    }

    /// Re-arms the one-shot timer for deferred taps and long presses (on
    /// the tap's run loop, so the recognizer only runs on this thread or
    /// under the lock).
    private func armTimer(_ deadline: Double?) {
        guard let loop = lock.withLock({ runLoop }) else { return }
        if let old = lock.withLock({ timer }) { CFRunLoopTimerInvalidate(old) }
        guard let deadline else { return }
        let delay = max(0, deadline - monotonicMs()) / 1000
        let t = CFRunLoopTimerCreateWithHandler(kCFAllocatorDefault, CFAbsoluteTimeGetCurrent() + delay, 0, 0, 0) { [weak self] _ in
            self?.tick()
        }
        lock.withLock { timer = t }
        CFRunLoopAddTimer(loop, t, .commonModes)
    }
}

/// The system's double-click interval in ms, at most 800 (else 500): the
/// default double-tap window. (NSEvent.doubleClickInterval without
/// AppKit's main thread.)
func systemDoubleClickMs() -> Double {
    let v = UserDefaults.standard.double(forKey: "com.apple.mouse.doubleClickThreshold")
    return v > 0 ? min(v, 0.8) * 1000 : 500
}
