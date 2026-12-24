import SwiftUI
import VoxtDesign
import VoxtKit

/// Explains Apple MDM Managed App Configuration and `voxt://setup` team provisioning on
/// personal devices, and displays the active organization and locked scopes on managed devices.
struct OrganizationMDMView: View {
    @ObservedObject var model: AppModel
    @State private var copiedLink = false
    @State private var copiedPlist = false
    @State private var linkUnavailable = false
    @Environment(\.voxtTheme) private var theme

    var body: some View {
        Form {
            Section {
                if model.activeManagedPolicy.isManaged {
                    VoxtSettingRow(
                        title: L("Status"),
                        value: L("Managed by MDM")
                    )
                    if let org = model.activeManagedOrganization, !org.isEmpty {
                        VoxtSettingRow(
                            title: L("Organization"),
                            value: org
                        )
                    }
                    let lockedNames = model.activeManagedPolicy.lockedScopes
                        .map(Self.scopeLabel)
                        .sorted()
                    if !lockedNames.isEmpty {
                        VoxtSettingRow(
                            title: L("Locked scopes"),
                            subtitle: lockedNames.joined(separator: ", "),
                            subtitleLineLimit: nil
                        )
                    }
                } else {
                    VoxtSettingRow(
                        title: L("Status"),
                        value: L("Personal (Not managed)")
                    )
                }
            } header: {
                VoxtSectionHeader(L("Management status"))
                    .textCase(nil)
            } footer: {
                Text(
                    model.activeManagedPolicy.isManaged
                        ? L("Managed configurations are pushed by your IT administrator. Locked settings cannot be exported, imported, or synced to personal iCloud.")
                        : L("Voxt supports zero-server enterprise deployment via Apple MDM Managed App Configuration and user-confirmed setup links. Personal devices have no restrictions.")
                )
                .voxtText(.footnote)
                .foregroundStyle(theme.colors.textSecondary.color)
            }

            if !model.isScopeLocked(.importExport) && !model.isScopeLocked(.providers) {
                Section {
                    Button {
                        if let url = model.generateShareableSetupURL() {
                            Clipboard.copy(url.absoluteString)
                            VoxtHaptics.success()
                            linkUnavailable = false
                            copiedLink = true
                            Task {
                                try? await Task.sleep(for: .seconds(1.5))
                                copiedLink = false
                            }
                        } else {
                            linkUnavailable = true
                        }
                    } label: {
                        VoxtSettingRow(
                            title: copiedLink ? L("Copied") : L("Copy setup link (no secrets)"),
                            subtitle: L("Share current endpoints, models, dictionary terms, and OAuth apps")
                        )
                    }
                    .buttonStyle(.plain)
                    .accessibilityIdentifier("mdm.copySetupLink")

                    if linkUnavailable {
                        Text(L("Configure a custom endpoint, model, or dictionary term first."))
                            .voxtText(.footnote)
                            .foregroundStyle(theme.colors.textSecondary.color)
                    }
                } header: {
                    VoxtSectionHeader(L("Team setup link"))
                        .textCase(nil)
                } footer: {
                    Text(L("Setup links never include API keys, OAuth tokens, or policy locks. Recipients review and confirm before applying."))
                        .voxtText(.footnote)
                        .foregroundStyle(theme.colors.textSecondary.color)
                }
            }

            Section {
                VoxtSettingRow(
                    title: L("1. Push App Configuration"),
                    subtitle: L("Deploy a managed plist via Jamf, Intune, Kandji, or Apple Business Manager"),
                    subtitleLineLimit: nil
                )
                VoxtSettingRow(
                    title: L("2. Define allowed scopes"),
                    subtitle: L("Pre-fill endpoints, models, optional keys, and lock specific scopes"),
                    subtitleLineLimit: nil
                )
                VoxtSettingRow(
                    title: L("3. Keep work isolated"),
                    subtitle: L("When any scope is locked, personal iCloud sync and settings export/import turn off automatically"),
                    subtitleLineLimit: nil
                )

                Button {
                    Clipboard.copy(VoxtProvisioningProfile.sampleMDMPlistXML)
                    VoxtHaptics.success()
                    copiedPlist = true
                    Task {
                        try? await Task.sleep(for: .seconds(1.5))
                        copiedPlist = false
                    }
                } label: {
                    VoxtSettingRow(title: copiedPlist ? L("Copied") : L("Copy sample MDM plist"))
                }
                .buttonStyle(.plain)
                .accessibilityIdentifier("mdm.copySamplePlist")
            } header: {
                VoxtSectionHeader(L("MDM deployment guide"))
                    .textCase(nil)
            }
        }
        .voxtGroupedSurface()
        .navigationTitle(L("Organization & MDM"))
        .inlineTitle()
        .hideTabBarOnPush()
    }

    private static func scopeLabel(_ scope: ManagedPolicyScope) -> String {
        switch scope {
        case .providers: return L("Providers")
        case .speechModel: return L("Speech models")
        case .languageModel: return L("Language models")
        case .mcpServers: return L("Connected apps")
        case .iCloudSync: return L("iCloud sync")
        case .importExport: return L("Transfer settings")
        case .dictionary: return L("Vocabulary")
        case .prompts: return L("Writing")
        case .resetData: return L("Reset all data…")
        }
    }
}
