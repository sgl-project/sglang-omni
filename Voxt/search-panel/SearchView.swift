import SwiftUI

struct SearchView: View {
  @ObservedObject var state: SearchState
  @FocusState private var focused: Bool
  @Environment(\.accessibilityReduceTransparency) private var solid
  var expandedChat: Bool {
    !state.item.turns.isEmpty || state.phase == .searching || !state.warning.isEmpty
      || !state.hotkeyError.isEmpty
  }
  var body: some View {
    VStack(spacing: 0) {
      if state.screen == .chat {
        windowTools.padding(.bottom, 8)
        if expandedChat {
          messages.padding(.bottom, 10)
        } else {
          PanelDragArea().frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        status
        composer
      } else {
        HStack {
          tool("chevron.backward", tr("Back", "返回")) { state.back() }
          Text(title).font(.headline)
          dragStrip
          if state.screen != .settings {
            tool("gearshape", tr("Settings", "设置")) { state.visit(.settings) }
          }
          closeButton
        }.disabled(state.busy)
        Divider().padding(.vertical, 8)
        if state.screen == .history { history } else { settings }
        status
      }
    }
    .padding(16).frame(maxWidth: .infinity, maxHeight: .infinity)
    .background {
      if solid {
        Color(nsColor: .windowBackgroundColor)
      } else {
        Rectangle().fill(.regularMaterial)
      }
    }
    .clipShape(RoundedRectangle(cornerRadius: 22))
    .overlay(RoundedRectangle(cornerRadius: 22).strokeBorder(.primary.opacity(0.13)))
    .onChange(of: state.focus) { focused = state.screen == .chat }
    .onAppear { focused = true }
    .alert(tr("Clear search history?", "清空搜索历史？"), isPresented: $state.clearingHistory) {
      Button(tr("Cancel", "取消"), role: .cancel) {}
      Button(tr("Delete", "删除"), role: .destructive) { state.clearSearchHistory() }
    } message: {
      Text(
        tr(
          "This deletes all saved voice searches on this Mac and closes the current conversation. This cannot be undone.",
          "将删除这台 Mac 上保存的所有语音搜索记录并关闭当前对话。此操作无法撤销。"))
    }
    .alert(tr("Switch services?", "切换服务？"), isPresented: $state.confirming) {
      Button(tr("Cancel", "取消"), role: .cancel) {}
      Button(tr("Switch", "切换")) { state.saveKeyOrApply() }
    } message: {
      Text(
        tr("Future questions may share up to six previous turns with ", "后续提问可能把最近六轮问答发送给 ")
          + routeName(state.candidate)
          + tr(". The search provider receives the search query.", "。搜索服务将接收查询词。"))
    }
  }
  var title: String {
    switch state.screen {
    case .history: return tr("Search history", "历史对话")
    case .settings: return tr("Voice Search · Defaults", "语音搜索 · 默认设置")
    default: return tr("Current conversation", "当前对话")
    }
  }
  func routeName(_ route: Route) -> String {
    let name = route.Service == "Custom" ? route.Endpoint : route.name
    return name + " · " + (route.paired ? state.models[route.Model] ?? route.Model : route.Model)
  }
  func tool(_ symbol: String, _ label: String, action: @escaping () -> Void) -> some View {
    Button(action: action) {
      Image(systemName: symbol).font(.system(size: 16, weight: .medium)).frame(
        width: 30, height: 30
      ).contentShape(Rectangle())
    }
    .buttonStyle(.plain).help(label).accessibilityLabel(label)
  }
  var dragStrip: some View {
    PanelDragArea().frame(maxWidth: .infinity).frame(height: 44).padding(.top, -14)
  }
  var closeButton: some View {
    tool("xmark", tr("Close window", "关闭窗口")) { state.closeWindow() }
      .foregroundStyle(.secondary)
  }
  var windowTools: some View {
    HStack(spacing: 4) {
      Button {
        state.newChat()
      } label: {
        HStack(spacing: 8) {
          Image(systemName: "square.and.pencil").font(.system(size: 14))
          Text(tr("New chat", "新建对话")).font(.system(size: 14))
        }
        .padding(.horizontal, 7).frame(height: 30)
        .foregroundStyle(.primary.opacity(0.8))
        .background(
          .primary.opacity(state.hoveringNewChat ? 0.07 : 0), in: RoundedRectangle(cornerRadius: 7)
        )
        .contentShape(Rectangle())
      }
      .buttonStyle(.plain).help(tr("New chat (⌘N)", "新建对话 (⌘N)"))
      .onHover { state.hoveringNewChat = $0 }.disabled(state.busy)
      dragStrip
      closeButton
    }
  }
  @ViewBuilder var status: some View {
    if !state.warning.isEmpty || !state.hotkeyError.isEmpty {
      HStack {
        Image(systemName: "exclamationmark.circle")
        Text(state.warning.isEmpty ? state.hotkeyError : state.warning).font(.callout)
          .textSelection(.enabled)
        Spacer()
        if state.retryVoice && state.draft.isEmpty {
          Button(tr("Try again", "重新录音")) { state.toggle() }
        } else if state.screen == .chat && !state.retryVoice {
          Button(tr("Settings", "设置")) {
            state.visit(state.hotkeyError.isEmpty ? .route : .settings)
          }
        }
      }.padding(.vertical, 8)
    }
  }
  var composer: some View {
    VStack(spacing: 9) {
      HStack(spacing: 8) {
        if state.recording && state.micReady {
          Image(systemName: "waveform").foregroundStyle(Color.accentColor)
        }
        if state.phase == .recognizing || (state.recording && !state.micReady) {
          ProgressView().controlSize(.small)
        }
        TextField(placeholder, text: $state.draft)
          .textFieldStyle(.plain).font(.system(size: 16)).focused($focused)
          .disabled(state.busy).onSubmit { state.submit() }
      }.padding(.horizontal, 8).frame(height: 21)
      HStack(spacing: 5) {
        Group {
          tool("clock.arrow.circlepath", tr("History", "历史对话")) { state.visit(.history) }
          Button {
            state.visit(.route)
          } label: {
            HStack(spacing: 5) {
              Image(systemName: "globe").font(.system(size: 16))
              Text(state.item.route.name).lineLimit(1)
            }
            .foregroundStyle(Color.primary).frame(height: 30)
          }.buttonStyle(.plain).help(tr("Search service", "联网搜索服务"))
          Button {
            state.visit(.route)
          } label: {
            HStack(spacing: 4) {
              Text(modelLabel).lineLimit(1).truncationMode(.middle).fontWeight(.semibold)
              Image(systemName: "chevron.down").font(.caption2)
            }.frame(height: 30)
          }.buttonStyle(.plain).help(tr("Answer model", "回答模型"))
        }.disabled(state.busy)
        PanelDragArea().frame(maxWidth: .infinity).frame(height: 30)

        tool(
          state.recording ? "stop.circle.fill" : "mic",
          state.recording
            ? tr("Stop and search", "结束并搜索") : tr("Record", "录音") + " " + state.shortcut
        ) { state.toggle() }
        .foregroundStyle(state.recording ? Color.red : Color.primary)
        .disabled(state.busy && !state.recording)
        Button {
          if state.phase == .searching { state.escape() } else { state.submit() }
        } label: {
          Image(systemName: state.phase == .searching ? "stop.fill" : "arrow.up").font(
            .system(size: 16, weight: .bold)
          ).foregroundStyle(Color(nsColor: .windowBackgroundColor)).frame(width: 32, height: 32)
            .background(.primary, in: Circle())
        }.buttonStyle(.plain).disabled(
          state.phase != .searching && !state.canSend
        )
        .accessibilityLabel(sendLabel).help(sendLabel)
      }.frame(height: 34)
    }.padding(.horizontal, 9).padding(.top, 14).padding(.bottom, 10)
      .background(.primary.opacity(0.065), in: RoundedRectangle(cornerRadius: 17))
      .overlay(RoundedRectangle(cornerRadius: 17).strokeBorder(.primary.opacity(0.12)))
  }
  var sendLabel: String {
    if state.phase == .searching { return tr("Cancel", "取消") }
    return state.recording ? tr("Stop and search", "结束并搜索") : tr("Send", "发送")
  }
  var modelLabel: String {
    let r = state.item.route
    return r.paired ? state.models[r.Model] ?? tr("Select model", "选择模型") : r.Model
  }
  var placeholder: String {
    if state.recording && !state.micReady { return tr("Connecting microphone…", "正在连接麦克风…") }
    if state.recording { return tr("Listening · tap again to search", "正在听 · 再按一次搜索") }
    if state.phase == .recognizing { return tr("Transcribing…", "正在识别…") }
    return state.item.turns.isEmpty ? tr("Ask Voxt", "说出或输入问题") : tr("Ask a follow-up", "继续追问")
  }
  var messages: some View {
    ScrollViewReader { proxy in
      ScrollView {
        LazyVStack(alignment: .leading, spacing: 20) {
          ForEach(state.item.turns.indices, id: \.self) { index in
            let turn = state.item.turns[index]
            question(turn.Question).id(index)
            HStack(alignment: .top, spacing: 12) {
              Image(systemName: "waveform").font(.system(size: 15, weight: .semibold)).frame(
                width: 27, height: 27
              ).background(.background, in: Circle())
              VStack(alignment: .leading, spacing: 12) {
                AnswerView(turn)
                if !turn.Sources.isEmpty {
                  Divider().padding(.top, 3)
                  Text(tr("Sources", "网页来源")).foregroundStyle(.secondary).font(
                    .callout.weight(.medium))
                }
                ForEach(turn.Sources.indices, id: \.self) { i in
                  let source = turn.Sources[i]
                  if let url = URL(string: source.URL), ["https", "http"].contains(url.scheme) {
                    Link(destination: url) {
                      HStack {
                        Text("\(i+1)").monospacedDigit()
                        VStack(alignment: .leading) {
                          Text(source.Title).lineLimit(2)
                          Text(url.host ?? "").font(.caption).foregroundStyle(Color.secondary)
                        }
                        Spacer()
                        Image(systemName: "arrow.up.right")
                      }.contentShape(Rectangle())
                    }.buttonStyle(.plain).help(source.URL)
                  }
                }
              }
            }
          }
          if state.phase == .searching {
            question(state.draft)
            HStack {
              ProgressView().controlSize(.small)
              Text(tr("Searching the web…", "正在搜索网页…"))
            }
          }
          Color.clear.frame(height: 1).id("bottom")
        }.padding(.horizontal, 8).padding(.vertical, 4)
      }.scrollIndicators(.hidden)
        .onAppear { if state.item.turns.count > 1 { proxy.scrollTo("bottom") } }
        .onChange(of: state.item.turns.count) {
          if !state.item.turns.isEmpty { proxy.scrollTo(state.item.turns.count - 1, anchor: .top) }
        }
        .onChange(of: state.phase) { if state.phase == .searching { proxy.scrollTo("bottom") } }
    }
  }
  func question(_ text: String) -> some View {
    HStack {
      Spacer(minLength: 26)
      Text(text).font(.system(size: 15)).textSelection(.enabled).padding(.horizontal, 15).padding(
        .vertical, 10
      ).background(.primary.opacity(0.08), in: RoundedRectangle(cornerRadius: 20))
    }
  }
  var history: some View {
    ScrollView {
      LazyVStack(alignment: .leading, spacing: 14) {
        if !state.keep || !state.history.isEmpty {
          Button(tr("Clear search history…", "清空搜索历史…"), role: .destructive) {
            state.clearingHistory = true
          }
        }
        if state.history.isEmpty {
          Text(
            state.keep
              ? tr("No saved searches yet.", "暂无搜索记录。")
              : tr(
                "History is off. Previously saved searches stay on this Mac until cleared.",
                "历史记录已关闭，之前保存的搜索仍会保留在本机，直至手动清空。"))
        }
        ForEach(state.history) { item in
          HStack {
            Button {
              state.item = item
              state.draft = ""
              state.back()
            } label: {
              VStack(alignment: .leading, spacing: 6) {
                Text(item.turns.first?.Question ?? "").font(.headline).lineLimit(2)
                Text(routeName(item.route)).foregroundStyle(.secondary)
                Text(item.date, style: .date).font(.caption)
              }.frame(maxWidth: .infinity, alignment: .leading).contentShape(Rectangle())
            }.buttonStyle(.plain)
            tool("trash", tr("Delete conversation", "删除对话")) { state.remove(item.id) }
          }
          Divider()
        }
      }
    }
  }
  var settings: some View {
    VStack {
      Form {
        if state.isSetup {
          Picker(tr("Tap shortcut", "点按快捷键"), selection: $state.keyLetter) {
            ForEach(["S", "J", "K", "G", "W"], id: \.self) { Text("⌃⌥" + $0).tag($0) }
          }
          Text(
            tr(
              "Tap once to record, again to search. New chats reuse your last search service and model.",
              "点按一次录音，再按一次搜索。新对话沿用上次的搜索服务和模型。")
          ).font(.callout)
        }
        Picker(
          tr("Web search", "联网搜索"),
          selection: Binding(
            get: { state.candidate.Service },
            set: { value in
              state.keyInput = ""
              state.candidate.select(value, model: state.models.keys.sorted().first ?? "")
            })
        ) {
          ForEach(services, id: \.self) { Text($0 == "Custom" ? tr("Custom", "自定义") : $0).tag($0) }
        }
        if state.candidate.Service == "Custom" {
          TextField(tr("Search URL", "搜索地址"), text: $state.candidate.Endpoint).onChange(
            of: state.candidate.Endpoint
          ) { state.keyInput = "" }
        }
        if state.candidate.paired {
          Picker(tr("Answer model", "回答模型"), selection: $state.candidate.Model) {
            if state.models[state.candidate.Model] == nil {
              Text(tr("Select a model", "请选择模型")).tag(state.candidate.Model)
            }
            ForEach(state.models.keys.sorted(), id: \.self) { id in
              Text(state.models[id] ?? id).tag(id)
            }
          }
          if state.models.isEmpty {
            Text(tr("Set up a language model in Voxt first.", "请先在 Voxt 设置中配置语言模型。"))
          }
        } else if state.candidate.Service != "Perplexity" {
          TextField(tr("Model ID", "模型 ID"), text: $state.candidate.Model)
        }
        if !state.isSetup {
          Text(tr("New chats also use this service and model.", "新对话也会使用这组服务和模型。"))
            .font(.callout).foregroundStyle(.secondary)
        }
        SecureField(
          tr("API key", "API 密钥"), text: $state.keyInput,
          prompt: Text(tr("Leave blank to keep saved key", "留空沿用已保存的密钥")))
        Text(
          tr(
            "Keys are stored in Keychain. Only search text goes to the search service. Follow-ups may include previous turns. Voice recognition uses Voxt’s dictation settings.",
            "密钥保存在钥匙串。联网服务接收文本查询，追问可能包含前文。语音识别沿用 Voxt 听写设置。")
        ).font(.callout).foregroundStyle(.secondary)
      }.formStyle(.grouped).scrollContentBackground(.hidden)
      HStack {
        Spacer()
        Button(tr("Cancel", "取消")) { state.back() }
        Button(tr("Save", "保存")) { state.commit() }.buttonStyle(.borderedProminent)
      }
    }.disabled(state.busy)
  }
}
