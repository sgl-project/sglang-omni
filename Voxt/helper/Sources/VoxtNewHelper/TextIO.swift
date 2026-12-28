import AppKit
import ApplicationServices
import VoxtNewHelperKit
import Carbon
import Foundation

// Text in and out of the app in front: what is focused (can it take
// text?), the selected text (Accessibility first, ⌘C as a fallback that
// puts the clipboard back, when the app allows it), inserting text
// (the clipboard, ⌘V, keys after it, then the old clipboard back if
// nobody wrote to it since), and reading a range of the focused field. Go decides the policy (when ⌘C is allowed,
// the delays, the keys); the helper does it, beside the event tap whose
// marker its posted keys carry.

final class TextIO: @unchecked Sendable {
    let front: FrontApps

    /// The clipboard restores still to come: an exit does them first.
    let restores = PendingRestores()
    @MainActor private(set) lazy var clipboard = PasteClipboard(.general)

    // Only the opaque key leaves the helper. Eviction or a helper restart leaves Copy available.
    private let taskFields = NSCache<NSString, TaskPaste.Field>()

    init(front: FrontApps) {
        self.front = front
        taskFields.countLimit = 64
    }

    static let textRoles: Set<String> = ["AXTextArea", "AXTextField", "AXComboBox", "AXSearchField"]

    private func requireTrust() throws {
        guard AXIsProcessTrusted() else { throw RPCError.denied(PermissionName.accessibility, "VoxtNew may not use Accessibility") }
    }

    /// skipOwn: when Voxt's own window has the keyboard focus while
    /// another app is in front, read that app's focused element instead
    /// (SelectionRead.readsFrontApp).
    private func focusedElement(pid: pid_t?, skipOwn: Bool = false) -> AXUIElement? {
        let sys = AXUIElementCreateSystemWide()
        AXUIElementSetMessagingTimeout(sys, 0.25)
        var ref: CFTypeRef?
        if AXUIElementCopyAttributeValue(sys, kAXFocusedUIElementAttribute as CFString, &ref) == .success, let ref,
           CFGetTypeID(ref) == AXUIElementGetTypeID() {
            let e = ref as! AXUIElement
            var owner: pid_t = 0
            AXUIElementGetPid(e, &owner)
            if !(skipOwn && SelectionRead.readsFrontApp(focusOwner: owner, front: pid ?? 0, own: [getpid(), getppid()])) {
                return e
            }
        }
        guard let pid, pid > 0 else { return nil }
        let app = AXUIElementCreateApplication(pid)
        AXUIElementSetMessagingTimeout(app, 0.25)
        if AXUIElementCopyAttributeValue(app, kAXFocusedUIElementAttribute as CFString, &ref) == .success, let ref,
           CFGetTypeID(ref) == AXUIElementGetTypeID() {
            return (ref as! AXUIElement)
        }
        return nil
    }

    private func string(_ e: AXUIElement, _ attr: String) -> String? {
        var v: CFTypeRef?
        guard AXUIElementCopyAttributeValue(e, attr as CFString, &v) == .success, let v else { return nil }
        if let s = v as? String { return s }
        if let a = v as? NSAttributedString { return a.string }
        return nil
    }

    private func range(_ e: AXUIElement) -> CFRange? {
        var v: CFTypeRef?
        guard AXUIElementCopyAttributeValue(e, kAXSelectedTextRangeAttribute as CFString, &v) == .success, let v,
              CFGetTypeID(v) == AXValueGetTypeID() else { return nil }
        var r = CFRange()
        return AXValueGetValue(v as! AXValue, .cfRange, &r) ? r : nil
    }

    /// The focused element: its app (the element's own process, which is
    /// not always the app in front), whether it takes text, and whether it
    /// is a password field (its subrole). Go decides where a result goes.
    /// Without Accessibility, permission_denied, as the other textio.*.
    func focus() async throws -> FocusResult {
        try requireTrust()
        let frontApp = await front.current()
        let pid = frontApp.pid
        guard let e = focusedElement(pid: pid_t(pid)) else { return FocusResult(pid: pid, app: pid != 0 ? frontApp : nil, error: "no focused element", systemPrompt: SystemPrompts.own(frontApp)) }
        var p: pid_t = 0
        AXUIElementGetPid(e, &p)
        var settable = DarwinBoolean(false)
        AXUIElementIsAttributeSettable(e, kAXValueAttribute as CFString, &settable)
        let role = string(e, kAXRoleAttribute)
        let r = range(e)
        let owner = Int(p) == pid ? frontApp : NSRunningApplication(processIdentifier: p).map(FrontApps.describe)
        return FocusResult(pid: Int(p), app: owner, role: role, subrole: string(e, kAXSubroleAttribute),
                           editable: settable.boolValue || Self.textRoles.contains(role ?? "") || inEditableRegion(e),
                           selection: r.map { TextRange(location: $0.location, length: $0.length) },
                           valueLength: string(e, kAXValueAttribute)?.utf16.count ?? 0, systemPrompt: SystemPrompts.own(frontApp, owner))
    }

    /// A web page's contenteditable region (WebKit and Chromium name its
    /// root in AXEditableAncestor; a page's plain text has none).
    private func inEditableRegion(_ e: AXUIElement) -> Bool {
        var v: CFTypeRef?
        return AXUIElementCopyAttributeValue(e, "AXEditableAncestor" as CFString, &v) == .success && v != nil
    }

    /// The text field with the focus in the app pid. Name the app in front:
    /// the system-wide focus can fail (kAXErrorCannotComplete on macOS 27.2).
    private func taskField(in pid: Int?, skipOwn: Bool) -> TaskPaste.Field? {
        guard let e = focusedElement(pid: pid.flatMap(pid_t.init(exactly:)), skipOwn: skipOwn) else { return nil }
        AXUIElementSetMessagingTimeout(e, 0.25)
        var owner: pid_t = 0
        guard AXUIElementGetPid(e, &owner) == .success, owner > 0, pid == nil || Int(owner) == pid,
              let role = string(e, kAXRoleAttribute), Self.textRoles.contains(role) || inEditableRegion(e),
              string(e, kAXSubroleAttribute) != "AXSecureTextField",
              let range = range(e), range.location >= 0, range.length >= 0 else { return nil }
        var selection: String?
        if range.length > 0 {
            selection = string(e, kAXSelectedTextAttribute)
            if selection?.utf16.count != range.length {
                selection = string(e, in: .init(location: range.location, length: range.length))
            }
        }
        return TaskPaste.Field(pid: Int(owner), element: e, range: range, selection: selection)
    }

    func selection(_ p: SelectionParams) async throws -> SelectionResult {
        try requireTrust()
        let pid = SelectionRead.app(asked: p.pid, front: await front.current().pid)
        let original = p.bindTaskField == true ? taskField(in: pid, skipOwn: true) : nil
        let world = SelectionWorld(
            read: { await self.readSelectionOnce(pid: pid, params: p) },
            now: { monotonicMs() },
            sleep: { ns in try? await Task.sleep(nanoseconds: ns) }
        )
        var result = try await Self.selection(p, world: world, copyWorld: .live { self.clipboard })
        if let original, original.matchesSelection(result.text), original.matches(taskField(in: pid, skipOwn: true)) {
            let key = UUID().uuidString
            taskFields.setObject(original, forKey: key as NSString)
            result.taskField = key
        }
        return result
    }

    /// One reading of the focused element for textio.selection: every
    /// fact the loop's decisions use (readSelectionOnce on the live
    /// element, a script in the tests).
    static func selection(_ p: SelectionParams, world: SelectionWorld, copyWorld: CopyWorld? = nil) async throws -> SelectionResult {
        let t0 = world.now()
        var steps: [String] = []
        var terminalFocused: (@Sendable () async -> Bool)?
        func done(_ text: String?, _ via: String, image: Data? = nil) -> SelectionResult {
            var result = SelectionResult(text: text, image: image, via: via, ms: round1(world.now() - t0), steps: steps)
            if terminalFocused != nil && result.text != nil {
                result.terminalOutput = true
            }
            return result
        }
        // A web editor's block selection reads as one blank space from
        // every AX attribute (Lark docs in Chrome): not text, but a sign
        // that something is selected, so the read goes on to ⌘C.
        var blankAX = false
        var caretOnly = false
        var emptyRead = false
        var settling = false
        // A web page's field with an empty caret (Chrome, Slack, a terminal
        // in Electron): the text may be selected outside the field, where
        // only ⌘C reads it.
        var webCaret = false
        while true {
            if let r = await world.read() {
                steps.append("focus=\(r.role ?? "?")")
                if r.secure { return done(nil, SelectionVia.none) }
                terminalFocused = r.terminalFocused
                if let s = r.selected, !s.isEmpty {
                    if SelectionRead.hasText(s) { return done(s, SelectionVia.ax) }
                    blankAX = true
                }
                steps.append("range=\(r.range.map { "\($0.location),\($0.length)" } ?? "nil")")
                if let rr = r.range, rr.length > 0, let s = r.ranged, !s.isEmpty {
                    if SelectionRead.hasText(s) { return done(s, SelectionVia.axRange) }
                    blankAX = true
                }
                if let marker = r.marker {
                    if !marker.isEmpty {
                        if SelectionRead.hasText(marker) { return done(marker, SelectionVia.axMarker) }
                        blankAX = true
                    } else {
                        steps.append("marker=empty")
                    }
                }
                caretOnly = SelectionRead.endsAtCaret(range: r.range.map { TextRange(location: $0.location, length: $0.length) },
                                                      editable: r.editable, blankSelection: blankAX)
                // Terminal output can be selected independently of the input
                // caret. A fresh copy can include the last line break.
                if terminalFocused != nil { break }
                // An empty reading on a non-editable element (a page's AX
                // or a PDF view lags the ⌘A the same way, #3835) settles
                // too — range empty or absent (fixture c23 reads an
                // AXGroup's range as nil); after the settle it falls
                // through to ⌘C, while a real editable caret stays
                // caret-only.
                webCaret = caretOnly && r.marker != nil && p.allowCopy == true && copyWorld.map { !SelectionRead.blocksCopy($0.heldFlags()) } == true
                emptyRead = !blankAX && !r.editable && (r.range?.length ?? 0) == 0
            } else {
                // focus=nil is a state (nothing is focused: the desktop),
                // not a value that can lag the ⌘A, so it does not settle.
                steps.append("focus=nil")
                caretOnly = false
                emptyRead = false
                webCaret = false
            }
            if webCaret { break } // ⌘C sees a selection made just now too
            // A caret can be the reading from before the selection: ⌘A and
            // the shortcut leave in one motion, and the accessibility
            // reading lags the keys. Read again for a moment before
            // concluding that nothing is selected (#4467).
            let settleMs = Double(p.caretSettleMs ?? Int(SelectionRead.defaultCaretSettleMs))
            guard caretOnly || emptyRead, SelectionRead.caretPending(elapsedMs: world.now() - t0, settleMs: settleMs) else { break }
            if !settling { steps.append(caretOnly ? "caret-settle" : "empty-settle"); settling = true }
            let pollMs = p.caretPollMs ?? Int(SelectionRead.defaultCaretPollMs)
            await world.sleep(UInt64(pollMs) * 1_000_000)
        }
        if caretOnly && !webCaret && terminalFocused == nil {
            steps.append("caret-only")
            return done(nil, SelectionVia.none)
        }
        guard p.allowCopy == true || terminalFocused != nil, let copyWorld else { return done(nil, SelectionVia.none) }
        let copyMs = Double(p.copyTimeoutMs ?? 300)
        let copied = await Self.copySelection(timeoutMs: webCaret ? min(copyMs, 300) : copyMs,
                                              modifierWaitMs: Double(p.modifierWaitMs ?? Int(SelectionRead.defaultModifierWaitMs)),
                                              world: copyWorld, terminalFocused: terminalFocused)
        steps.append(copied.note)
        if webCaret, let text = copied.text, SelectionRead.isWholeLine(text) {
            steps.append("a whole line")
            return done(nil, SelectionVia.none)
        }
        return done(copied.text, copied.text != nil ? SelectionVia.copy : SelectionVia.none, image: copied.image)
    }

    /// The focused element's facts for one selection reading; nil when
    /// nothing is focused.
    private func readSelectionOnce(pid: Int, params: SelectionParams) async -> SelectionReading? {
        guard let e = focusedElement(pid: pid_t(pid), skipOwn: true) else { return nil }
        if params.terminalCopy != nil, string(e, kAXSubroleAttribute) == "AXSecureTextField" {
            return SelectionReading(editable: false, secure: true)
        }
        var r = SelectionReading(role: string(e, kAXRoleAttribute), selected: string(e, kAXSelectedTextAttribute),
                                 range: range(e), ranged: nil, marker: nil, editable: false)
        if let cr = r.range, cr.length > 0 {
            var rr = cr
            var v: CFTypeRef?
            if let axr = AXValueCreate(.cfRange, &rr),
               AXUIElementCopyParameterizedAttributeValue(e, kAXStringForRangeParameterizedAttribute as CFString, axr, &v) == .success,
               let s = v as? String, !s.isEmpty {
                r.ranged = s
            }
        }
        // WebKit's and Chromium's text markers: "" when reading the range
        // failed or it is empty ("marker=empty" in the steps).
        var marker: CFTypeRef?
        if AXUIElementCopyAttributeValue(e, "AXSelectedTextMarkerRange" as CFString, &marker) == .success, let marker {
            var v: CFTypeRef?
            if AXUIElementCopyParameterizedAttributeValue(e, "AXStringForTextMarkerRange" as CFString, marker, &v) == .success,
               let s = v as? String, !s.isEmpty {
                r.marker = s
            } else {
                r.marker = ""
            }
        }
        var settable = DarwinBoolean(false)
        AXUIElementIsAttributeSettable(e, kAXValueAttribute as CFString, &settable)
        r.editable = settable.boolValue || inEditableRegion(e)
        if let mode = params.terminalCopy, params.pid == pid, pid > 0,
           let target = TerminalFocus(e, pid: pid, mode: mode, allowCopy: params.allowCopy == true, role: r.role,
                                      caretOnly: r.range?.length == 0 && r.marker == nil && r.selected?.isEmpty != false) {
            r.terminalFocused = {
                let front = await onMain { NSWorkspace.shared.frontmostApplication?.processIdentifier }
                return self.secureInputOwner() == nil && target.matches(front: front) { self.focusedElement(pid: $0) }
            }
        }
        return r
    }

    /// How long the clipboard stays still before the ⌘C's result is read.
    static let copySettleMs = 50.0

    /// ⌘C, wait for the clipboard to change, read it, put the old one back.
    static func copySelection(timeoutMs: Double, modifierWaitMs: Double, world: CopyWorld,
                              terminalFocused: (@Sendable () async -> Bool)? = nil) async -> (text: String?, image: Data?, note: String) {
        // Keys the user still holds (Control of a Control+C shortcut) turn
        // the helper's ⌘C into another key in the app: wait for them to lift.
        var f = world.heldFlags()
        if SelectionRead.blocksCopy(f) {
            let deadline = world.now() + modifierWaitMs
            repeat {
                await world.sleep(25_000_000)
                f = world.heldFlags()
            } while SelectionRead.blocksCopy(f) && world.now() < deadline
            // Still held (a hold-to-record shortcut keeps its key down
            // through the dictation): a posted ⌘C would reach the app as
            // a chord that copies nothing (Chrome reads Control+⌘C as no
            // copy, #3835). Skip the copy; no contaminated key is posted.
            guard !SelectionRead.blocksCopy(f) else { return (nil, nil, "copy: skipped" + flags(f)) }
        }
        let held = flags(f)
        let key = await world.copyKey()
        func terminalUnchanged(_ count: Int) async -> Bool {
            guard let terminalFocused else { return true }
            guard !Task.isCancelled, await terminalFocused(), await world.changeCount() == count else { return false }
            return !Task.isCancelled
        }
        // The snapshot comes after the wait: a clipboard change during it
        // is someone's newer clipboard, not the ⌘C's result, and it is
        // what the restore puts back.
        let (snap, c0) = await world.snapshot()
        guard await terminalUnchanged(c0) else { return (nil, nil, "copy: terminal changed") }
        // A modifier may have gone down while the earlier paste finished.
        f = world.heldFlags()
        guard !SelectionRead.blocksCopy(f) else { return (nil, nil, "copy: skipped" + flags(f)) }
        world.postCopy(key)
        let deadline = world.now() + timeoutMs
        var changed = false
        while world.now() < deadline {
            if await world.changeCount() != c0 {
                changed = true
                break
            }
            await world.sleep(10_000_000)
        }
        guard changed else { return (nil, nil, "copy: clipboard unchanged" + held) }
        // Some editors write a copied selection in more than one step (the
        // text, then more types a moment later): read once the clipboard
        // has been still for copySettleMs, so the restore comes after the
        // last write and the user's clipboard ends as it was (VX-141).
        let polls = Int(copySettleMs / 10)
        var last = await world.changeCount(), still = 0
        for _ in 0..<Int((timeoutMs + copySettleMs) / 10) where still < polls {
            await world.sleep(10_000_000)
            let c = await world.changeCount()
            if c == last { still += 1 } else { last = c; still = 0 }
        }
        // If focus moved while waiting for Copy, the clipboard may belong
        // to another app. Neither translate its text nor restore over it.
        guard await terminalUnchanged(last) else { return (nil, nil, "copy: terminal changed") }
        let (text, types, data, file) = await world.readAndRestore(snap)
        // A write that still lands just after the restore is the app's
        // copy, not the user's: put the user's clipboard back once more.
        let ours = await world.changeCount()
        await world.sleep(UInt64(copySettleMs) * 1_000_000)
        let latest = await world.changeCount()
        if latest != ours, await terminalUnchanged(latest) { await world.restore(snap) }
        let selected = ClipboardPicture.imageForCopiedSelection(types: types, data: data, file: file, maxSide: screenMaxSide, text: text)
        let image = selected.flatMap { ScreenWindow.jpeg($0) }
        return (text?.isEmpty == false ? text : nil, image, "copy: changed" + held)
    }

    private func originalField(_ key: String?) -> TaskPaste.Field? {
        key.flatMap { taskFields.object(forKey: $0 as NSString) }
    }

    func paste(_ p: PasteParams) async throws -> PasteResult {
        let t0 = monotonicMs()
        try requireTrust()
        let targetOnly = p.targetOnly == true
        if targetOnly {
            let now = await front.current()
            if p.yieldToPrompt == true, ScreenWindow.systemAsks(front: now) {
                return PasteResult(posted: false, restored: false, clipboardTaken: false, ms: round1(monotonicMs() - t0), front: now, systemPrompt: true)
            }
            guard let original = originalField(p.taskField), original.pid == p.targetPid, original.matches(taskField(in: now.pid, skipOwn: false)) else {
                return PasteResult(posted: false, restored: false, clipboardTaken: false, ms: round1(monotonicMs() - t0))
            }
        }
        var frontPid = 0
        if let target = p.targetPid, target != 0 {
            let now = await front.current()
            var owner: pid_t = 0
            if now.pid != target, let e = focusedElement(pid: pid_t(now.pid)) { AXUIElementGetPid(e, &owner) }
            if !PasteChecker.targetReached(target, front: now.pid, focusOwner: owner != 0 ? Int(owner) : nil) {
                return PasteResult(posted: false, restored: false, clipboardTaken: false, ms: round1(monotonicMs() - t0), front: now)
            }
            frontPid = now.pid
        }
        let verifyMs = Double(max(0, p.verifyMs ?? 0))
        // The element the text should go into, as it reads before ⌘V.
        var watched: AXUIElement?
        var before = FieldReading(length: nil, selection: nil)
        if verifyMs > 0 {
            if frontPid == 0 { frontPid = await front.current().pid }
            watched = focusedElement(pid: pid_t(frontPid))
            if let e = watched {
                // A hung app must not hold the check up: 0.25 s a read.
                AXUIElementSetMessagingTimeout(e, 0.25)
                before = reading(e)
            }
        }
        let restore = !(p.keepClipboard ?? false)
        // Where Accessibility shows no cursor (WeChat, a web page), whether
        // the app asks for the text tells if ⌘V had somewhere to go.
        let blind = verifyMs > 0 && restore && !targetOnly &&
            (!before.readable || watched.flatMap { string($0, kAXRoleAttribute) } == "AXWebArea")
        let (board, ours, wrote, promise, pasteKey) = await onMain {
            let board = self.clipboard
            let promise = blind ? PromisedText(p.text) : nil
            let write = board.writeChecked(p.text, restore: restore || targetOnly, promise: promise)
            return (board, write.count, write.wrote, promise, shortcutKey("v", us: UInt16(kVK_ANSI_V)))
        }
        let secure = secureInputOwner()
        if targetOnly {
            // Focus may have moved during the AX reads or clipboard snapshot.
            let refused = await onMain {
                let now = NSWorkspace.shared.frontmostApplication.map(FrontApps.describe) ?? App(pid: 0, bundleId: nil, name: nil)
                return TaskPaste.send(target: p.targetPid, front: now, original: self.originalField(p.taskField),
                                      focused: self.taskField(in: now.pid, skipOwn: false),
                                      ready: wrote && board.board.changeCount == ours,
                                      asks: p.yieldToPrompt == true && ScreenWindow.systemAsks(front: now),
                                      start: t0, post: { TaskPaste.post(to: $0, key: pasteKey) }, putBack: {
                                          let restored = board.restore(ours)
                                          return (restored, !restored)
                                      })
            }
            if let refused { return refused }
            if !restore { _ = await board.keep(ours) }
        } else {
            postKey(pasteKey, flags: .maskCommand)
        }
        let posted = monotonicMs()

        // The check: did the element change?
        var check: String?
        var checkMs: Double?
        var field: PasteField?
        var last: FieldReading?
        if verifyMs > 0 {
            var saw = false
            var moved = false
            if let e = watched, before.readable {
                let deadline = posted + verifyMs
                while true {
                    try? await Task.sleep(nanoseconds: 25_000_000)
                    let r = reading(e)
                    last = r
                    if PasteChecker.compare(before, r) == .changed {
                        saw = true
                        break
                    }
                    if monotonicMs() >= deadline { break }
                }
                if !saw, let now = focusedElement(pid: pid_t(frontPid)) { moved = !CFEqual(now, e) }
            }
            check = PasteChecker.outcome(sawChange: saw, before: before, last: last, focusMoved: moved)
            if check == PasteCheck.unchanged, let e = watched,
               string(e, kAXRoleAttribute) == "AXWebArea" || inEditableRegion(e) {
                // Chromium/GitHub editors often accept ⌘V while AX still reads the same length.
                check = PasteCheck.unknown
                checkMs = nil
            }
            if let promise, check == PasteCheck.unknown {
                while !promise.asked, monotonicMs() < posted + verifyMs {
                    try? await Task.sleep(for: .milliseconds(25))
                }
                check = PasteChecker.blindOutcome(asked: promise.asked, ours: await onMain { board.board.changeCount == ours })
            }
            if check != PasteCheck.unknown { checkMs = round1(monotonicMs() - posted) }
            field = PasteField(role: watched.flatMap { string($0, kAXRoleAttribute) }, before: before.state, after: last?.state)
        }
        let unchanged = check == PasteCheck.unchanged

        // The keys after it, not into a field the text did not reach.
        var pressSkipped = false
        if let keys = p.press, !keys.isEmpty {
            if unchanged || targetOnly {
                pressSkipped = true
            } else {
                let wait = Double(max(0, p.pressDelayMs ?? 120)) - (monotonicMs() - posted)
                if wait > 0 { try? await Task.sleep(nanoseconds: UInt64(wait * 1_000_000)) }
                for k in keys { postKey(UInt16(clamping: k.key), flags: flags(k.modifiers ?? [])) }
            }
        }

        // Leave an unchanged field's result on the clipboard for a manual paste.
        var result = PasteResult(posted: true, restored: false, clipboardTaken: false, ms: 0,
                                 check: check, checkMs: checkMs, field: field, secureInput: secure,
                                 pressSkipped: pressSkipped ? true : nil)
        if restore && unchanged {
            if await onMain({ promise != nil ? board.keepPromised(p.text, ours) : board.keep(ours) }) { result.kept = true }
        } else if restore {
            let elapsed = monotonicMs() - posted
            let wait = PasteChecker.restoreWaitMs(before: before, after: last, elapsedMs: elapsed,
                                                  verifyMs: verifyMs, restoreDelayMs: Double(max(0, p.restoreDelayMs ?? 500)))
            if verifyMs > 0 && wait > 0 {
                // A marker-only web editor cannot tell us more. A native field may publish its value one poll later.
                let follow = check == PasteCheck.inserted && before.length != nil &&
                    PasteChecker.compare(before, last, includeCaret: false) != .changed
                let element = follow ? watched : nil
                let initial = before
                board.schedule(ours, in: restores) { [self] in
                    await waitForRestore(until: posted + elapsed + wait, posted: posted, before: initial, element: element)
                }
                result.restorePending = true
            } else {
                let pending = restores.add { onMainSync { _ = board.restore(ours) } }
                if wait > 0 { try? await Task.sleep(for: .milliseconds(wait)) }
                result.restored = await board.restore(ours)
                result.clipboardTaken = !result.restored
                restores.done(pending)
            }
        }
        result.ms = round1(monotonicMs() - t0)
        return result
    }

    private func waitForRestore(until deadline: Double, posted: Double, before: FieldReading, element: AXUIElement?) async {
        var remaining = deadline - monotonicMs()
        while let element, remaining > 25 {
            try? await Task.sleep(for: .milliseconds(25))
            let change = PasteChecker.compare(before, reading(element), includeCaret: false)
            if change == .changed {
                remaining = posted + PasteChecker.minimumRestoreMs - monotonicMs()
                break
            }
            remaining = deadline - monotonicMs()
            if change == .unreadable { break }
        }
        if remaining > 0 { try? await Task.sleep(for: .milliseconds(remaining)) }
    }

    /// What a paste's check reads of e: the value's length and digest
    /// (only the length past 200 000 characters), the selection, the
    /// selected text marker range's digest.
    private func reading(_ e: AXUIElement) -> FieldReading {
        var count: Int?
        var v: CFTypeRef?
        if AXUIElementCopyAttributeValue(e, kAXNumberOfCharactersAttribute as CFString, &v) == .success, let n = v as? Int {
            count = n
        }
        var length: Int?
        var digest: Int?
        if (count ?? 0) <= 200_000, let value = string(e, kAXValueAttribute) {
            length = value.utf16.count
            digest = PasteChecker.digest(value)
        } else {
            length = count
        }
        var marker: Int?
        var m: CFTypeRef?
        if AXUIElementCopyAttributeValue(e, "AXSelectedTextMarkerRange" as CFString, &m) == .success, let m,
           CFGetTypeID(m) == AXTextMarkerRangeGetTypeID() {
            // Opaque markers: their bytes say where (the node and offset).
            let r = m as! AXTextMarkerRange
            var bytes = Data()
            for t in [AXTextMarkerRangeCopyStartMarker(r), AXTextMarkerRangeCopyEndMarker(r)] {
                bytes.append(AXTextMarkerGetBytePtr(t), count: AXTextMarkerGetLength(t))
            }
            var h = Hasher()
            h.combine(bytes)
            marker = h.finalize()
        }
        return FieldReading(length: length, digest: digest, selection: range(e).map { TextRange(location: $0.location, length: $0.length) },
                            marker: marker)
    }

    /// A range of the focused element's text in app p.pid, which must be
    /// in front and hold the focus (dictionary learning: the field a
    /// result was pasted into). TextRead has the rules: never a password
    /// field or under secure input, the whole value only when it is small.
    /// The text never goes to the log.
    func read(_ p: ReadParams) async throws -> ReadResult {
        try requireTrust()
        guard await front.current().pid == p.pid else { return ReadResult(error: ReadError.notFront) }
        guard let e = focusedElement(pid: pid_t(p.pid)) else { return ReadResult(error: ReadError.noFocus) }
        var owner: pid_t = 0
        AXUIElementGetPid(e, &owner)
        // A panel of another process has the focus: its text is not the target's.
        guard Int(owner) == p.pid else { return ReadResult(error: ReadError.notFront) }
        // A hung app must not hold the helper up: 0.25 s a call.
        AXUIElementSetMessagingTimeout(e, 0.25)
        if TextRead.refuses(subrole: string(e, kAXSubroleAttribute), secureInputOwner: secureInputOwner()?.pid, target: p.pid) {
            return ReadResult(error: ReadError.secure)
        }
        var count: Int?
        var v: CFTypeRef?
        if AXUIElementCopyAttributeValue(e, kAXNumberOfCharactersAttribute as CFString, &v) == .success, let n = v as? Int {
            count = n
        }
        guard var r = TextRead.read(p.range, length: count, byRange: { string(e, in: $0) }, value: { string(e, kAXValueAttribute) }) else {
            return ReadResult(error: ReadError.unreadable)
        }
        r.element = Int(bitPattern: CFHash(e))
        return r
    }

    /// The text of r in e (AXStringForRange), nil when e has none.
    private func string(_ e: AXUIElement, in r: VoxtNewHelperKit.TextRange) -> String? { // Carbon has a TextRange too
        var cf = CFRange(location: r.location, length: r.length)
        var v: CFTypeRef?
        guard let axr = AXValueCreate(.cfRange, &cf),
              AXUIElementCopyParameterizedAttributeValue(e, kAXStringForRangeParameterizedAttribute as CFString, axr, &v) == .success, let v
        else { return nil }
        if let s = v as? String { return s }
        if let a = v as? NSAttributedString { return a.string }
        return nil
    }

    /// The app that has secure event input on (a password field focused,
    /// Terminal's Secure Keyboard Entry), nil when it is off. The owner's
    /// pid is the login session's kCGSSessionSecureInputPID (what
    /// `ioreg -l | grep SecureInput` shows); 0 when it is not there.
    private func secureInputOwner() -> App? {
        var pid = 0
        if let d = CGSessionCopyCurrentDictionary() as? [String: Any], let n = d["kCGSSessionSecureInputPID"] as? Int {
            pid = n
        }
        guard IsSecureEventInputEnabled() || pid != 0 else { return nil }
        if pid > 0, let a = NSRunningApplication(processIdentifier: pid_t(pid)) { return FrontApps.describe(a) }
        return App(pid: pid, bundleId: nil, name: nil)
    }

    /// The modifiers in f besides ⌘, as " held=control+shift"; "" for none.
    private static func flags(_ f: CGEventFlags) -> String {
        let names = [(CGEventFlags.maskControl, "control"), (.maskAlternate, "option"), (.maskShift, "shift"), (.maskSecondaryFn, "fn")]
            .filter { f.contains($0.0) }.map(\.1)
        return names.isEmpty ? "" : " held=" + names.joined(separator: "+")
    }

    private func flags(_ modifiers: [String]) -> CGEventFlags {
        var f: CGEventFlags = []
        for m in modifiers {
            switch m {
            case "command": f.insert(.maskCommand)
            case "shift": f.insert(.maskShift)
            case "option": f.insert(.maskAlternate)
            case "control": f.insert(.maskControl)
            default: break
            }
        }
        return f
    }
}

/// One key press (down and up), marked as VoxtNew's own (the event tap
/// lets it through). The key-up carries no modifiers: macOS keeps those
/// of the last key event as held, and an app that then posts a click
/// without setting its flags (SGLive) would send a ⌘-click.
func keyEvents(_ key: UInt16, flags: CGEventFlags) -> [CGEvent] {
    let src = CGEventSource(stateID: .hidSystemState)
    return [true, false].compactMap { down in
        guard let e = CGEvent(keyboardEventSource: src, virtualKey: key, keyDown: down) else { return nil }
        e.flags = down ? flags : []
        e.setIntegerValueField(.eventSourceUserData, value: InjectedEvent.marker)
        return e
    }
}

/// Posts one key press at the HID level.
func postKey(_ key: UInt16, flags: CGEventFlags) {
    for e in keyEvents(key, flags: flags) { e.post(tap: .cghidEventTap) }
}

/// One reading of the focused element for textio.selection: every fact
/// the loop's decisions use. marker is nil when the element has no text
/// marker range, "" when reading it failed or it is empty.
struct SelectionReading: Sendable {
    var role: String?
    var selected: String?
    var range: CFRange?
    var ranged: String?
    var marker: String?
    var editable: Bool
    var secure = false
    var terminalFocused: (@Sendable () async -> Bool)?
}

/// What TextIO.selection runs against: one reading of the focused
/// element per poll, the clock and the sleep. The tests script the
/// readings; the helper runs the live one.
struct SelectionWorld: Sendable {
    var read: @Sendable () async -> SelectionReading?
    var now: @Sendable () -> Double
    var sleep: @Sendable (UInt64) async -> Void
}

/// What TextIO.copySelection runs against: the clipboard, the keys
/// still held, the posted ⌘C, the clock and the sleeps. The tests drive
/// a fake one; the helper runs the live one.
struct CopyWorld: Sendable {
    var snapshot: @Sendable () async -> ([[NSPasteboard.PasteboardType: Data]], Int)
    var changeCount: @Sendable () async -> Int
    var heldFlags: @Sendable () -> CGEventFlags
    /// The key of C in the keyboard layout in use.
    var copyKey: @Sendable () async -> UInt16
    var postCopy: @Sendable (UInt16) -> Void
    var readAndRestore: @Sendable ([[NSPasteboard.PasteboardType: Data]]) async -> (String?, [String], [String: Data], URL?)
    /// Puts the snapshot back again (a late write by the app).
    var restore: @Sendable ([[NSPasteboard.PasteboardType: Data]]) async -> Void = { _ in }
    var now: @Sendable () -> Double
    var sleep: @Sendable (UInt64) async -> Void

    static func live(_ clipboard: @escaping @MainActor @Sendable () -> PasteClipboard) -> CopyWorld {
        CopyWorld(
            snapshot: { await clipboard().snapshotForSelection() },
            changeCount: { await onMain { clipboard().board.changeCount } },
            heldFlags: { CGEventSource.flagsState(.hidSystemState) },
            copyKey: { await onMain { shortcutKey("c", us: UInt16(kVK_ANSI_C)) } },
            postCopy: { postKey($0, flags: .maskCommand) },
            readAndRestore: { snap in
                await onMain { () -> (String?, [String], [String: Data], URL?) in
                    let pb = clipboard().board
                    let text = pb.string(forType: .string)
                    let types = (pb.types ?? []).map(\.rawValue)
                    let data = ClipboardPicture.copiedSelectionImageData(types: types, text: text) {
                        pb.data(forType: NSPasteboard.PasteboardType($0))
                    }
                    let file = (pb.readObjects(forClasses: [NSURL.self], options: [.urlReadingFileURLsOnly: true]) as? [URL])?.first
                    Clipboard.restore(pb, snap)
                    return (text, types, data, file)
                }
            },
            restore: { snap in await onMain { Clipboard.restore(clipboard().board, snap) } },
            now: { monotonicMs() },
            sleep: { ns in try? await Task.sleep(nanoseconds: ns) }
        )
    }
}
