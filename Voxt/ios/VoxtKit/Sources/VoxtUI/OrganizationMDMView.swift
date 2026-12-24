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
    @State private var showTeamDeployment = false
    @Environment(\.voxtTheme) private var theme

    var body: some View {
        Form {
            Section {
                if model.activeManagedPolicy.isManaged {
                    VoxtSettingRow(
                        title: L("Status"),
                        value: L("Managed by IT")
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
                    HStack {
                        VoxtSettingRow(title: L("Work profile isolation"))
                        VoxtBadge(L("Active"))
                    }
                    if model.isScopeLocked(.mcpServers) {
                        HStack {
                            VoxtSettingRow(title: L("Connected apps"))
                            VoxtBadge(L("Locked by policy"))
                        }
                    }
                } else {
                    VoxtSettingRow(
                        title: L("Personal device"),
                        subtitle: L("Not managed by an organization. Settings stay on this device and iCloud."),
                        subtitleLineLimit: nil
                    )
                }
            } header: {
                VoxtSectionHeader(L("Management status"))
                    .textCase(nil)
            } footer: {
                if model.activeManagedPolicy.isManaged {
                    Text(L("Managed configurations are pushed by your IT administrator. Locked settings cannot be exported, imported, or synced to personal iCloud."))
                        .voxtText(.footnote)
                        .foregroundStyle(theme.colors.textSecondary.color)
                }
            }

            if !model.activeManagedPolicy.isManaged {
                Section {
                    DisclosureGroup(isExpanded: $showTeamDeployment) {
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
                    } label: {
                        VoxtSettingRow(
                            title: L("Need to deploy to a team?"),
                            subtitle: L("View Apple MDM deployment guide")
                        )
                    }
                    .accessibilityIdentifier("mdm.teamDisclosure")
                }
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
