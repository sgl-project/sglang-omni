// Compile with State.swift only. The test never opens a panel or contacts a service.
import Foundation

final class SearchPanel {
  let closing = false, isVisible = false
  func present(compact: Bool) {}
  func compact() {}
  func expand() {}
  var dismissed = false
  func dismiss() { dismissed = true }
}

@main struct LastRouteTest {
  @MainActor static func main() throws {
    let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    defer { try? FileManager.default.removeItem(at: dir) }
    let state = SearchState(dir)
    state.panel = SearchPanel()
    state.prefs.key = "J"
    state.screen = .route
    let chosen = Route(Service: "Custom", Model: "local", Endpoint: "https://example.org/search")
    state.models = ["local": "Local"]
    state.candidate = chosen
    state.commit()
    state.newChat()
    precondition(state.item.route == chosen)
    let restored = SearchState(dir)
    restored.panel = SearchPanel()
    precondition(restored.item.route == chosen && restored.prefs.key == "J")
    let old = ThreadRecord(
      turns: [Turn(Question: "Q", Answer: "A", Sources: [])],
      route: Route(Service: "Gemini", Model: "test"))
    restored.item = old
    restored.newChat()
    precondition(restored.item.route == chosen)
    restored.item = old
    restored.draft = "follow up"
    restored.submit()
    precondition(SearchState(dir).item.route == old.route)
    restored.closeWindow()
    precondition(restored.panel.dismissed && !restored.busy && restored.screen == .chat)
    restored.newChat()
    precondition(restored.item.turns.isEmpty && restored.item.route == old.route)
    restored.phase = .listening
    precondition(restored.canSend)
    restored.receive(Response(Op: "partial", Text: "unfinished"))
    restored.submit()
    precondition(restored.phase == .recognizing && !restored.canSend)
    restored.submit()
    restored.receive(Response(Op: "recognized", Text: "complete question"))
    precondition(restored.phase == .searching && restored.draft == "complete question")
    restored.receive(Response(Op: "recognized", Text: "duplicate"))
    restored.closeWindow()
    restored.phase = .listening
    restored.submit()
    restored.receive(Response(Op: "noInput"))
    precondition(restored.phase == .idle && !restored.canSend)
    restored.updateHistory(Response(Op: "models", Keep: true))
    restored.item = old
    restored.save()
    restored.updateHistory(Response(Op: "models", Keep: false))
    restored.item.turns.append(Turn(Question: "private", Answer: "private", Sources: []))
    restored.updateHistory(Response(Op: "models", Keep: true))
    restored.save()
    precondition(restored.history.first?.turns.count == 1)
    restored.updateHistory(Response(Op: "models", Keep: false))
    restored.clearSearchHistory()
    restored.clearSearchHistory()
    precondition(restored.warning.isEmpty && restored.item.turns.isEmpty)
    let fresh = SearchState(dir)
    fresh.updateHistory(Response(Op: "models", Keep: true))
    precondition(fresh.history.isEmpty && fresh.prefs.route == old.route)
    restored.item = old
    restored.screen = .route
    restored.candidate = chosen
    restored.models = state.models
    restored.commit()
    precondition(restored.confirming && SearchState(dir).item.route == old.route)
  }
}
