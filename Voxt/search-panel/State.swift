import AppKit
import Carbon
import SwiftUI

let zh = CommandLine.arguments.dropFirst(2).first?.hasPrefix("zh") == true
func tr(_ en: String, _ cn: String) -> String { zh ? cn : en }
let services = ["OpenAI", "Perplexity", "Gemini", "Grok", "DeepSeek", "Tavily", "Custom"]
struct Route: Codable, Equatable {
  var Service = "OpenAI", Model = "gpt-5", Endpoint = ""
  var paired: Bool { Service == "Tavily" || Service == "Custom" }
  var name: String { Service == "Custom" ? tr("Custom", "自定义") : Service }
  mutating func select(_ value: String, model: String) {
    Service = value
    Model =
      [
        "OpenAI": "gpt-5", "Perplexity": "fast", "Gemini": "gemini-helium", "Grok": "grok-4.7",
        "DeepSeek": "deepseek-flash",
      ][value] ?? model
    if Service != "Custom" { Endpoint = "" }
  }
}
struct Source: Codable { let Title, URL: String }
struct Turn: Codable {
  let Question, Answer: String
  let Sources: [Source]
}
struct ThreadRecord: Codable, Identifiable {
  var id = UUID(), date = Date(), turns = [Turn]()
  var route: Route
}
struct Preferences: Codable {
  var route = Route()
  var key = "S"
}
struct Response: Decodable {
  let Op: String
  var Text: String?, Turn: Turn?, Models: [String: String]?, Keep: Bool?, Days: Int?, Count: Int?
}
struct Out: Encodable {
  struct Query: Encodable {
    var Service, Model, Endpoint, Query: String
    var Previous: [Turn]
  }
  let Op, Key: String
  var Request: Query
}

enum Screen { case chat, history, settings, route }
enum Phase { case idle, listening, recognizing, searching, saving }

@MainActor final class SearchState: ObservableObject {
  @Published var item = ThreadRecord(route: Route())
  @Published var history = [ThreadRecord]()
  @Published var prefs = Preferences()
  @Published var models = [String: String]()
  @Published var screen = Screen.chat
  @Published var phase = Phase.idle
  @Published var draft = ""
  @Published var hoveringNewChat = false
  @Published var micReady = false
  @Published var retryVoice = false
  @Published var warning = "" {
    didSet { if warning.isEmpty { retryVoice = false } }
  }
  @Published var hotkeyError = ""
  @Published var keyInput = ""
  @Published var candidate = Route()
  @Published var confirming = false
  @Published var clearingHistory = false
  // Never retroactively persist a thread used while history was disabled.
  private var privateThread: UUID?
  @Published var keyLetter = "S"
  @Published var focus = 0

  var panel: SearchPanel!
  var folder: URL
  var keep = false, days = 0, count = 0
  var binding: EventHotKeyRef?
  var ready = false
  var visible: Bool { panel.isVisible }
  var busy: Bool { phase != .idle }
  var recording: Bool { phase == .listening }
  var shortcut: String { "⌃⌥" + prefs.key }
  var isSetup: Bool { screen == .settings }
  init(_ url: URL) {
    folder = url.appendingPathComponent("VoiceSearch", isDirectory: true)
    do {
      try FileManager.default.createDirectory(
        at: folder, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
      if let data = try? Data(contentsOf: file("settings")) {
        prefs = try JSONDecoder().decode(Preferences.self, from: data)
      }
      item.route = prefs.route
    } catch { storageError() }
  }
  func file(_ name: String) -> URL { folder.appendingPathComponent(name + ".json") }
  func storageError() { warning = tr("Cannot access local search data.", "无法读写本机的搜索数据。") }
  func write<T: Encodable>(_ data: T, _ name: String) {
    do { try JSONEncoder().encode(data).write(to: file(name), options: .atomic) } catch {
      storageError()
    }
  }
  func updateHistory(_ reply: Response) {
    let wasKeeping = keep
    keep = reply.Keep == true
    days = reply.Days ?? 0
    count = reply.Count ?? 0
    if !keep {
      if !item.turns.isEmpty || phase == .searching { privateThread = item.id }
      history = []
      return
    }
    if !wasKeeping, let data = try? Data(contentsOf: file("history")) {
      do { history = try JSONDecoder().decode([ThreadRecord].self, from: data) } catch {
        keep = false
        storageError()
        return
      }
    }
    let before = history.count
    prune()
    if before != history.count { write(history, "history") }
  }
  func prune() {
    if days > 0 { history.removeAll { Date().timeIntervalSince($0.date) > Double(days) * 86400 } }
    if count > 0 { history = Array(history.prefix(count)) }
  }
  func save() {
    guard keep, item.id != privateThread, !item.turns.isEmpty else { return }
    history.removeAll { $0.id == item.id }
    item.date = Date()
    history.insert(item, at: 0)
    prune()
    write(history, "history")
  }
  func clearSearchHistory() {
    do {
      try FileManager.default.removeItem(at: file("history"))
    } catch CocoaError.fileNoSuchFile {
      // An empty library already satisfies the request.
    } catch {
      storageError()
      return
    }
    history = []
    if !item.turns.isEmpty {
      item = ThreadRecord(route: prefs.route)
      draft = ""
    }
    warning = ""
  }
  func remove(_ id: UUID) {
    history.removeAll { $0.id == id }
    write(history, "history")
    if item.id == id {
      item = ThreadRecord(route: prefs.route)
      draft = ""
    }
  }
  func send(_ op: String, key: String = "", route: Route? = nil) {
    let cfg = route ?? item.route
    let q = Out.Query(
      Service: cfg.Service, Model: cfg.Model, Endpoint: cfg.Endpoint,
      Query: op == "query" ? draft : "", Previous: op == "query" ? Array(item.turns.suffix(6)) : [])
    do {
      var data = try JSONEncoder().encode(Out(Op: op, Key: key, Request: q))
      data.append(10)
      try FileHandle.standardOutput.write(contentsOf: data)
    } catch { NSApp.terminate(nil) }
  }
  func receive(_ msg: Response) {
    switch msg.Op {
    case "models":
      models = msg.Models ?? [:]
      updateHistory(msg)
      if !ready {
        ready = true
        if !registerKey(prefs.key) {
          panel.present(compact: false)
          visit(.settings)
        }
      }
    case "open": show()
    case "micReady": if recording { micReady = true }
    case "noInput", "noWords":
      guard recording || phase == .recognizing else { return }
      phase = .idle
      draft = ""
      warning =
        msg.Op == "noInput"
        ? tr("No mic signal. Wait for “Listening” before speaking.", "未收到麦克风信号，请等到显示「正在听」再说话")
        : tr("No words detected. Check your microphone input.", "未识别到语音，请检查麦克风输入")
      retryVoice = true
      if visible { panel.expand() }
    case "partial": if recording { draft = msg.Text ?? "" }
    case "recognized":
      guard phase == .recognizing else { return }
      phase = .idle
      draft = msg.Text ?? ""
      submit()
    case "answer":
      guard phase == .searching, let turn = msg.Turn else { return }
      item.turns.append(turn)
      phase = .idle
      draft = ""
      save()
      focus += 1
    case "error":
      if recording || phase == .recognizing { draft = "" }
      phase = .idle
      warning = msg.Text ?? ""
      if visible { panel.expand() }
    case "saved":
      phase = .idle
      keyInput = ""
      apply()
    default: break
    }
  }
  func show() {
    if panel.closing { return }
    send("models")
    if !visible { newChat() }
    panel.present(
      compact: item.turns.isEmpty && warning.isEmpty && hotkeyError.isEmpty && screen == .chat)
    focus += 1
  }
  func newChat() {
    guard !busy, !clearingHistory, !confirming else { return }
    item = ThreadRecord(route: prefs.route)
    draft = ""
    warning = ""
    back()
  }
  func back() {
    screen = .chat
    keyInput = ""
    warning = ""
    if visible && item.turns.isEmpty && hotkeyError.isEmpty { panel.compact() }
    focus += 1
  }
  func closeWindow() {
    guard !panel.closing, phase != .saving else { return }
    if busy {
      send("cancel")
      phase = .idle
    }
    keyInput = ""
    draft = ""
    screen = .chat
    panel.dismiss()
  }
  func escape() {
    if confirming {
      confirming = false
      return
    }
    if phase == .saving { return }
    if busy {
      send("cancel")
      if phase != .searching { draft = "" }
      phase = .idle
      warning = ""
      focus += 1
      return
    }
    if screen != .chat {
      back()
      return
    }
    panel.dismiss()
  }
  func toggle() {
    if panel.closing { return }
    guard !confirming, screen == .chat else { return }
    if recording {
      phase = .recognizing
      send("stop")
      return
    }
    guard !busy else { return }
    if !visible { show() }
    if !draft.isEmpty {
      warning = tr("Send or clear your text before recording.", "请先发送或清空输入框中的文字。")
      panel.expand()
      return
    }
    warning = ""
    micReady = false
    phase = .listening
    send("start")
  }
  var canSend: Bool {
    recording || (!busy && !draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
  }
  func submit() {
    if recording {
      toggle()
      return
    }
    if panel.closing { return }
    guard canSend else { return }
    panel.expand()
    warning = ""
    if item.route.paired && models[item.route.Model] == nil {
      warning = tr("Choose an available answer model.", "请先选择可用的回答模型。")
      return
    }
    // Browsing history alone must not change the next chat's provider.
    if prefs.route != item.route {
      prefs.route = item.route
      write(prefs, "settings")
    }
    if !keep { privateThread = item.id }
    phase = .searching
    send("query")
  }
  func visit(_ tab: Screen) {
    guard !busy else { return }
    send("models")
    warning = ""
    keyInput = ""
    candidate = tab == .settings ? prefs.route : item.route
    keyLetter = prefs.key
    screen = tab
    panel.expand()
  }
  func commit() {
    if candidate.Model.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty && !candidate.paired
    {
      warning = tr("Enter a model ID.", "请填写模型 ID。")
      return
    }
    if candidate.paired && models[candidate.Model] == nil {
      warning = tr("Select an answer model.", "请选择回答模型。")
      return
    }
    if candidate.Service == "Custom" {
      guard let u = URLComponents(string: candidate.Endpoint), u.host != nil, u.query == nil,
        u.user == nil, u.fragment == nil,
        u.scheme == "https"
          || (u.scheme == "http" && ["localhost", "127.0.0.1", "::1"].contains(u.host ?? ""))
      else {
        warning = tr(
          "Use HTTPS or a local URL without credentials or query parameters.",
          "请填 HTTPS 或本机网址，不要包含凭据或查询参数。")
        return
      }
    }
    if !isSetup && !item.turns.isEmpty && candidate != item.route {
      confirming = true
      return
    }
    saveKeyOrApply()
  }
  func saveKeyOrApply() {
    if !keyInput.isEmpty {
      phase = .saving
      send("save", key: keyInput, route: candidate)
    } else {
      apply()
    }
  }
  func apply() {
    if isSetup {
      if keyLetter != prefs.key && !registerKey(keyLetter) { return }
      prefs.key = keyLetter
      if item.turns.isEmpty { item.route = candidate }
    } else {
      item.route = candidate
    }
    prefs.route = candidate
    let updateHistory = !isSetup && !item.turns.isEmpty
    back()
    if updateHistory { save() }
    write(prefs, "settings")
  }
  @discardableResult func registerKey(_ letter: String) -> Bool {
    guard
      let code = [
        "S": kVK_ANSI_S, "J": kVK_ANSI_J, "K": kVK_ANSI_K, "G": kVK_ANSI_G, "W": kVK_ANSI_W,
      ][letter]
    else { return false }
    var next: EventHotKeyRef?
    let id = EventHotKeyID(signature: 0x5658_5351, id: 1)
    let result = RegisterEventHotKey(
      UInt32(code), UInt32(controlKey | optionKey), id, GetApplicationEventTarget(), 0, &next)
    if result != noErr {
      hotkeyError = tr("Shortcut unavailable. Pick another in settings.", "快捷键不可用，请在设置中更换。")
      return false
    }
    if let binding { UnregisterEventHotKey(binding) }
    binding = next
    hotkeyError = ""
    return true
  }
}
