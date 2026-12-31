import AppKit
import Carbon
import SwiftUI

// SwiftUI's hosting view can consume background mouse events on a borderless panel.
// Only explicit empty regions participate in window dragging.
struct PanelDragArea: NSViewRepresentable {
  final class Surface: NSView {
    override var mouseDownCanMoveWindow: Bool { false }
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }
    override func resetCursorRects() {
      addCursorRect(bounds, cursor: .openHand)
    }
    override func mouseDown(with event: NSEvent) {
      guard let panel = window as? SearchPanel, !panel.closing else { return }
      panel.manuallyPlaced = true
      panel.performDrag(with: event)
    }
  }
  func makeNSView(context: Context) -> Surface { Surface() }
  func updateNSView(_ view: Surface, context: Context) {}
}

@MainActor final class SearchPanel: NSPanel {
  var manuallyPlaced = false
  override var canBecomeKey: Bool { true }
  override var canBecomeMain: Bool { false }
  weak var state: SearchState?
  var epoch = 0
  var closing = false
  override func cancelOperation(_ sender: Any?) { state?.escape() }
  override func performClose(_ sender: Any?) { state?.closeWindow() }
  init(_ model: SearchState) {
    super.init(
      contentRect: NSRect(x: 0, y: 0, width: 576, height: 560),
      styleMask: [.borderless, .resizable, .nonactivatingPanel], backing: .buffered, defer: false)
    state = model
    isFloatingPanel = true
    level = NSWindow.Level(rawValue: 8)
    isReleasedWhenClosed = false
    hidesOnDeactivate = false
    backgroundColor = .clear
    isOpaque = false
    hasShadow = true
    collectionBehavior = [.moveToActiveSpace, .fullScreenAuxiliary]
    isMovable = true
    isMovableByWindowBackground = false
    let host = NSHostingView(rootView: SearchView(state: model))
    host.sizingOptions = []
    contentView = host
    minSize = NSSize(width: 430, height: 160)
    center()
  }
  func sizeTo(_ height: CGFloat) {
    guard let bounds = screen?.visibleFrame ?? NSScreen.main?.visibleFrame else { return }
    var r = frame
    r.size.height = min(height, bounds.height)
    let y = manuallyPlaced ? frame.maxY - r.height : frame.midY - r.height / 2
    r.origin.y = max(bounds.minY, min(bounds.maxY - r.height, y))
    setFrame(r, display: true, animate: false)
  }
  func compact() {
    minSize.height = 160
    sizeTo(160)
  }
  func expand() {
    if frame.height < 400 { sizeTo(558) }
    minSize.height = 360
  }
  func present(compact small: Bool) {
    epoch += 1
    if !isVisible {
      if let display = NSScreen.screens.first(where: { $0.frame.contains(NSEvent.mouseLocation) }) {
        let region = display.visibleFrame
        if !manuallyPlaced || display != screen || !region.intersects(frame) {
          manuallyPlaced = false
          setFrameOrigin(
            NSPoint(x: region.midX - frame.width / 2, y: region.midY - frame.height / 2))
        }
      }
      if small { compact() } else { expand() }
    }
    let animate = !isVisible && !NSWorkspace.shared.accessibilityDisplayShouldReduceMotion
    alphaValue = animate ? 0 : 1
    makeKeyAndOrderFront(nil)
    if animate {
      NSAnimationContext.runAnimationGroup { ctx in
        ctx.duration = 0.16
        animator().alphaValue = 1
      }
    }
  }
  func dismiss() {
    guard !closing else { return }
    epoch += 1
    let stamp = epoch
    if NSWorkspace.shared.accessibilityDisplayShouldReduceMotion {
      orderOut(nil)
      return
    }
    closing = true
    let original = frame
    NSAnimationContext.runAnimationGroup { ctx in
      ctx.duration = 0.32
      ctx.timingFunction = CAMediaTimingFunction(name: .easeOut)
      animator().alphaValue = 0
      animator().setFrame(
        original.insetBy(dx: original.width * 0.01, dy: original.height * 0.01), display: true)
    } completionHandler: { [weak self] in
      DispatchQueue.main.async {
        guard let self, self.epoch == stamp else { return }
        self.closing = false
        self.orderOut(nil)
        self.setFrame(original, display: false)
        self.alphaValue = 1
      }
    }
  }
}

#if !PANEL_TEST
  @MainActor final class Owner: NSObject, NSApplicationDelegate {
    var state: SearchState!
    func applicationDidFinishLaunching(_ notification: Notification) {
      guard CommandLine.arguments.count >= 3 else {
        NSApp.terminate(nil)
        return
      }
      let s = SearchState(URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true))
      state = s
      s.panel = SearchPanel(s)
      var events = [
        EventTypeSpec(
          eventClass: OSType(kEventClassKeyboard), eventKind: UInt32(kEventHotKeyPressed)),
        EventTypeSpec(
          eventClass: OSType(kEventClassKeyboard), eventKind: UInt32(kEventHotKeyReleased)),
      ]
      InstallEventHandler(
        GetApplicationEventTarget(),
        { _, event, _ in
          guard let event else { return OSStatus(eventNotHandledErr) }
          let down = GetEventKind(event) == UInt32(kEventHotKeyPressed)
          DispatchQueue.main.async {
            if down && !owner.pressed { owner.state.toggle() }
            owner.pressed = down
          }
          return noErr
        }, 2, &events, nil, nil)
      NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak self] event in
        guard let self else { return event }
        if self.state.confirming || self.state.clearingHistory { return event }
        if event.keyCode == 53 {
          self.state.escape()
          return nil
        }
        if event.modifierFlags.intersection(.deviceIndependentFlagsMask) == .command,
          let key = event.charactersIgnoringModifiers
        {
          let actions = ["v": "paste:", "c": "copy:", "a": "selectAll:", "x": "cut:", "z": "undo:"]
          if let name = actions[key] {
            NSApp.sendAction(NSSelectorFromString(name), to: nil, from: nil)
            return nil
          }
          if key == "w" {
            self.state.closeWindow()
            return nil
          }
          if key == "," {
            self.state.visit(.settings)
            return nil
          }
          if key == "n" {
            self.state.newChat()
            return nil
          }
        }
        return event
      }
      DispatchQueue.global(qos: .userInitiated).async {
        while let line = readLine() {
          if let msg = try? JSONDecoder().decode(Response.self, from: Data(line.utf8)) {
            DispatchQueue.main.async { owner.state.receive(msg) }
          }
        }
        DispatchQueue.main.async { NSApp.terminate(nil) }
      }
    }
    var pressed = false
  }

  @MainActor let owner = Owner()
  @main struct Start {
    @MainActor static func main() {
      let app = NSApplication.shared
      app.setActivationPolicy(.accessory)
      app.delegate = owner
      app.run()
    }
  }
#endif
