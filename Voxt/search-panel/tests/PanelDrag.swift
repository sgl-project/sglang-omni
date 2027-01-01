// Compile with the panel sources and -D PANEL_TEST. Never order the test panel onscreen.
import AppKit

@main struct DragTest {
  @MainActor static func main() throws {
    NSApplication.shared.setActivationPolicy(.prohibited)
    let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    defer { try? FileManager.default.removeItem(at: dir) }
    let state = SearchState(dir)
    let panel = SearchPanel(state)
    state.panel = panel
    panel.compact()
    let host = panel.contentView!
    func isDrag(_ x: CGFloat, _ y: CGFloat) -> Bool {
      host.layoutSubtreeIfNeeded()
      let pt = host.convert(NSPoint(x: x, y: host.bounds.height - y), from: nil)
      let hit = host.hitTest(host.convert(pt, to: host.superview))
      return hit is PanelDragArea.Surface
    }
    guard isDrag(280, 26), !isDrag(50, 30), !isDrag(545, 30), !isDrag(120, 82) else {
      print(
        "Header, New chat, close, input:", isDrag(280, 26), isDrag(50, 30), isDrag(545, 30),
        isDrag(120, 82))
      exit(1)
    }
    panel.manuallyPlaced = true
    let area = NSScreen.main!.visibleFrame
    panel.setFrameTopLeftPoint(NSPoint(x: area.minX + 36, y: area.maxY - 24))
    let origin = panel.frame
    let sample = Turn(
      Question: "Weather today?",
      Answer: """
        Weather around the world:

        *   **New York, NY:** Partly cloudy with a low risk of thunderstorms[1].
        *   **Beijing:** 晴朗，气温 6°C[1]。

        1. Check forecasts.
        2. [Unsafe link](file:///tmp)
        """, Sources: [Source(Title: "Forecast", URL: "https://example.org")])
    let blocks = AnswerBlock.parse(sample)
    precondition(blocks.map(\.marker) == ["", "•", "•", "1.", "2."])
    precondition(
      blocks[1].text.runs.contains {
        $0.inlinePresentationIntent?.contains(.stronglyEmphasized) == true
      })
    precondition(blocks[2].text.runs.contains { $0.link?.host == "example.org" })
    precondition(blocks[4].text.runs.allSatisfy { $0.link == nil })
    state.item.turns = [sample]
    panel.expand()
    for screen in [Screen.chat, .history, .settings, .route] {
      state.screen = screen
      RunLoop.current.run(until: Date().addingTimeInterval(0.05))
      guard isDrag(315, 26), !isDrag(545, 30) else {
        print("Unexpected header hit on", screen)
        exit(1)
      }
    }
    state.screen = .chat
    panel.compact()
    precondition(panel.frame == origin && !panel.isVisible)
  }
}
