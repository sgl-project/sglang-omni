import KotoSessionKit
import SwiftUI
import VoxtDesign
import VoxtKit

/// Quiet monochrome provenance chip(s) rendered on Meeting / History cards after
/// an entry has been sent to Notion, Feishu, Lark, Linear, or a custom MCP server.
struct SentReceiptsRow: View {
    let receipts: [KotoMCPSentReceipt]
    @Environment(\.openURL) private var openURL
    @Environment(\.voxtTheme) private var theme

    var body: some View {
        if !receipts.isEmpty {
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: VoxtSpacing.sp2) {
                    ForEach(receipts) { receipt in
                        Button {
                            if let raw = receipt.url, let url = URL(string: raw) {
                                openURL(url)
                            }
                        } label: {
                            HStack(spacing: 5) {
                                Text(L("Saved to %@", receipt.connectorName))
                                    .font(.system(size: 11.5, weight: .semibold))
                                if receipt.url != nil {
                                    Image(systemName: "arrow.up.right")
                                        .font(.system(size: 10, weight: .semibold))
                                }
                            }
                            .foregroundStyle(theme.colors.textPrimary.color)
                            .padding(.horizontal, 10)
                            .padding(.vertical, 5)
                            .background(
                                Capsule().fill(theme.colors.control.color)
                            )
                            .overlay(
                                Capsule().strokeBorder(theme.colors.divider.color, lineWidth: VoxtBorder.hairline)
                            )
                        }
                        .buttonStyle(.plain)
                        .disabled(receipt.url == nil)
                        .accessibilityIdentifier("meeting.receipt.\(receipt.connectorID)")
                    }
                }
            }
        }
    }
}

/// Point-of-action bottom sheet (`发送到`):
/// - Content scope segmented toggle (`Summary` | `Summary + Transcript` | `Transcript`)
/// - Connected app rows with remembered destination + in-place `Send` -> spinner -> `Open ↗`
/// - Zero-connector Just-in-Time OAuth empty state (`Connect Notion` / `Connect Feishu`)
struct SendToConnectorSheet: View {
    @ObservedObject var model: AppModel
    @State var entry: HistoryEntry?
    @State var artifact: HistoryArtifact?
    var onEntryUpdated: ((HistoryEntry) -> Void)?
    var onArtifactUpdated: ((HistoryArtifact) -> Void)?

    @State private var selectedScope: KotoMCPContentScope = .summaryOnly
    @State private var sendingID: String?
    @State private var connectingID: String?
    @State private var errorMessage: String?
    @State private var showManageConnectors = false
    @Environment(\.openURL) private var openURL
    @Environment(\.dismiss) private var dismiss
    @Environment(\.voxtTheme) private var theme

    init(
        model: AppModel,
        entry: HistoryEntry,
        artifact: HistoryArtifact? = nil,
        onEntryUpdated: ((HistoryEntry) -> Void)? = nil,
        onArtifactUpdated: ((HistoryArtifact) -> Void)? = nil
    ) {
        self.model = model
        _entry = State(initialValue: entry)
        _artifact = State(initialValue: artifact)
        self.onEntryUpdated = onEntryUpdated
        self.onArtifactUpdated = onArtifactUpdated
    }

    init(
        model: AppModel,
        artifact: HistoryArtifact,
        onArtifactUpdated: ((HistoryArtifact) -> Void)? = nil
    ) {
        self.model = model
        _entry = State(initialValue: nil)
        _artifact = State(initialValue: artifact)
        self.onEntryUpdated = nil
        self.onArtifactUpdated = onArtifactUpdated
    }

    private var hasSummary: Bool {
        if let m = artifact?.summary ?? entry?.meeting {
            return m.hasSummaryContent
        }
        return false
    }

    private var connectedApps: [KotoMCPServerConfig] {
        model.connectedConnectors
    }

    var body: some View {
        NavigationStack {
            VStack(alignment: .leading, spacing: VoxtSpacing.sp4) {
                if hasSummary {
                    VoxtSegmentedControl(
                        options: [
                            VoxtSegmentOption(.summaryOnly, title: L("Summary only"), accessibilityIdentifier: "send.scope.summary"),
                            VoxtSegmentOption(.summaryAndTranscript, title: L("Summary + Transcript"), accessibilityIdentifier: "send.scope.both"),
                            VoxtSegmentOption(.transcriptOnly, title: L("Transcript only"), accessibilityIdentifier: "send.scope.transcript"),
                        ],
                        selection: $selectedScope,
                        style: .pill
                    )
                }

                if let errorMessage {
                    VoxtNotice(tone: .error, message: errorMessage)
                }

                let connected = model.connectedConnectors
                if connected.isEmpty {
                    zeroConnectorEmptyState
                } else {
                    ScrollView {
                        VStack(spacing: VoxtSpacing.sp2) {
                            ForEach(connected) { config in
                                connectedAppRow(config)
                            }
                        }
                    }
                }

                Divider()

                Button {
                    showManageConnectors = true
                } label: {
                    HStack {
                        Text(L("Manage connected apps"))
                            .voxtText(.callout)
                            .foregroundStyle(theme.colors.textSecondary.color)
                        Spacer()
                        Image(systemName: "chevron.right")
                            .font(.system(size: 12, weight: .semibold))
                            .foregroundStyle(theme.colors.textMuted.color)
                    }
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityIdentifier("send.manageConnectors")
            }
            .padding(.horizontal, VoxtSpacing.sp4)
            .padding(.vertical, VoxtSpacing.sp3)
            .background(theme.colors.canvas.color)
            .navigationTitle(L("Send to"))
            .inlineTitle()
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button(L("Done")) { dismiss() }
                }
            }
            .sheet(isPresented: $showManageConnectors) {
                NavigationStack {
                    ConnectorsView(model: model)
                        .toolbar {
                            ToolbarItem(placement: .cancellationAction) {
                                Button(L("Done")) { showManageConnectors = false }
                            }
                        }
                }
                .voxtThemed()
            }
            .onAppear {
                selectedScope = hasSummary
                    ? (connectedApps.first?.contentScope ?? .summaryAndTranscript)
                    : .transcriptOnly
            }
        }
        .presentationDetents([.medium, .large])
        .presentationDragIndicator(.visible)
    }

    private var zeroConnectorEmptyState: some View {
        VStack(alignment: .leading, spacing: VoxtSpacing.sp3) {
            Text(L("No connected apps yet"))
                .voxtText(.cardTitle)
                .foregroundStyle(theme.colors.textPrimary.color)
            Text(L("Connect Notion or Feishu in one tap to send this note directly."))
                .voxtText(.callout)
                .foregroundStyle(theme.colors.textSecondary.color)

            VStack(spacing: VoxtSpacing.sp2) {
                quickConnectRow(id: "notion")
                quickConnectRow(id: "feishu")
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.vertical, VoxtSpacing.sp2)
    }

    @ViewBuilder
    private func quickConnectRow(id: String) -> some View {
        if let config = model.connector(id: id) {
            HStack(spacing: VoxtSpacing.sp3) {
                MonochromeConnectorTile(
                    glyph: MonochromeConnectorTile.glyph(for: config),
                    bundledID: VoxtConnectorDirectory.preset(id: config.id)?.id,
                    faviconURL: config.faviconURL,
                    fallbackURLs: VoxtConnectorDirectory.fallbackFaviconURLs(websiteDomain: config.websiteDomain, endpoint: config.endpoint)
                )
                VStack(alignment: .leading, spacing: 2) {
                    Text(model.localizedConnectorName(config))
                        .voxtText(.body)
                        .foregroundStyle(theme.colors.textPrimary.color)
                    Text(model.connectorOutcomeSubtitle(config))
                        .voxtText(.caption)
                        .foregroundStyle(theme.colors.textSecondary.color)
                        .lineLimit(1)
                }
                Spacer()
                Button {
                    quickConnect(id: id)
                } label: {
                    if connectingID == id {
                        ProgressView().controlSize(.small)
                    } else {
                        Text(L("Connect"))
                    }
                }
                .buttonStyle(.voxt(.primary, size: .compact))
                .disabled(connectingID != nil || sendingID != nil)
            }
            .padding(12)
            .background(
                RoundedRectangle(cornerRadius: 12, style: .continuous)
                    .fill(theme.colors.elevatedCard.color)
            )
            .overlay(
                RoundedRectangle(cornerRadius: 12, style: .continuous)
                    .strokeBorder(theme.colors.divider.color, lineWidth: VoxtBorder.hairline)
            )
        }
    }

    @ViewBuilder
    private func connectedAppRow(_ config: KotoMCPServerConfig) -> some View {
        let existingReceipt = (artifact?.summary.sentReceipts ?? entry?.meeting?.sentReceipts ?? []).first(where: { $0.connectorID == config.id })
        HStack(spacing: VoxtSpacing.sp3) {
            MonochromeConnectorTile(
                glyph: MonochromeConnectorTile.glyph(for: config),
                bundledID: VoxtConnectorDirectory.preset(id: config.id)?.id,
                faviconURL: config.faviconURL,
                fallbackURLs: VoxtConnectorDirectory.fallbackFaviconURLs(websiteDomain: config.websiteDomain, endpoint: config.endpoint)
            )
            VStack(alignment: .leading, spacing: 2) {
                Text(model.localizedConnectorName(config))
                    .voxtText(.body)
                    .foregroundStyle(theme.colors.textPrimary.color)
                if config.needsReconnect {
                    Text(L("Session expired"))
                        .voxtText(.caption)
                        .foregroundStyle(theme.colors.textSecondary.color)
                        .lineLimit(1)
                } else if existingReceipt != nil {
                    Text(L("Saved"))
                        .voxtText(.caption)
                        .foregroundStyle(theme.colors.textSecondary.color)
                        .lineLimit(1)
                } else {
                    Text(model.defaultDestinationDisplay(for: config))
                        .voxtText(.caption)
                        .foregroundStyle(theme.colors.textSecondary.color)
                        .lineLimit(1)
                }
            }
            Spacer(minLength: VoxtSpacing.sp2)

            if sendingID == config.id || connectingID == config.id {
                ProgressView()
                    .controlSize(.small)
                    .padding(.horizontal, 12)
            } else if config.needsReconnect {
                Button(L("Reconnect")) {
                    if config.authMode == .oauth {
                        quickConnect(id: config.id)
                    } else {
                        showManageConnectors = true
                    }
                }
                .buttonStyle(.voxt(.secondary, size: .compact))
                .disabled(sendingID != nil || connectingID != nil)
            } else if let receipt = existingReceipt,
                      let raw = receipt.url,
                      let url = URL(string: raw),
                      let scheme = url.scheme?.lowercased(),
                      scheme == "https" || scheme == "http" {
                HStack(spacing: 6) {
                    Button {
                        openURL(url)
                    } label: {
                        HStack(spacing: 4) {
                            Text(L("Open"))
                            Image(systemName: "arrow.up.right")
                                .font(.system(size: 10, weight: .semibold))
                        }
                    }
                    .buttonStyle(.voxt(.secondary, size: .compact))

                    Button {
                        send(to: config.id)
                    } label: {
                        Image(systemName: "arrow.clockwise")
                            .font(.system(size: 11, weight: .semibold))
                    }
                    .buttonStyle(.voxt(.subtle, size: .compact))
                    .disabled(sendingID != nil || connectingID != nil)
                    .accessibilityLabel(L("Send again"))
                }
            } else {
                Button(existingReceipt == nil ? L("Send") : L("Send again")) {
                    send(to: config.id)
                }
                .buttonStyle(.voxt(existingReceipt == nil ? .primary : .secondary, size: .compact))
                .disabled(sendingID != nil || connectingID != nil)
                .accessibilityIdentifier("send.action.\(config.id)")
            }
        }
        .padding(12)
        .background(
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .fill(theme.colors.elevatedCard.color)
        )
        .overlay(
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .strokeBorder(theme.colors.divider.color, lineWidth: VoxtBorder.hairline)
        )
    }

    private func send(to connectorID: String) {
        guard sendingID == nil else { return }
        sendingID = connectorID
        errorMessage = nil
        VoxtHaptics.selection()
        Task { @MainActor in
            defer { sendingID = nil }
            do {
                if let currentArtifact = artifact {
                    let (_, updated) = try await model.sendArtifactToConnector(
                        artifact: currentArtifact,
                        connectorID: connectorID,
                        scopeOverride: selectedScope
                    )
                    artifact = updated
                    onArtifactUpdated?(updated)
                } else if let currentEntry = entry {
                    let (_, updated) = try await model.sendEntryToConnector(
                        entry: currentEntry,
                        connectorID: connectorID,
                        scopeOverride: selectedScope
                    )
                    entry = updated
                    onEntryUpdated?(updated)
                }
                VoxtHaptics.success()
            } catch {
                errorMessage = VoxtErrorDisplay.message(for: error)
            }
        }
    }

    private func quickConnect(id: String) {
        connectingID = id
        errorMessage = nil
        Task {
            defer { connectingID = nil }
            do {
                _ = try await model.connectConnectorOAuth(id: id)
            } catch {
                if !((error as? CoreError)?.code == CoreError.cancelled || error is CancellationError) {
                    errorMessage = VoxtErrorDisplay.message(for: error)
                }
            }
        }
    }
}
