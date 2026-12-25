import SwiftUI
import VoxtDesign
import VoxtKit

/// Dictionary settings using System 1 progressive disclosure:
/// - Default Simple Mode (80% of users): `Terms` only + quiet `Advanced` toggle.
/// - Opt-in Advanced Mode: reveals `Speech context` (ASR-only, with honest per-engine
///   support indicator) and `Cleanup rules` (LLM-only, free-form plain language or Markdown).
struct DictionarySettings: View {
    @ObservedObject var model: AppModel
    var focusSpeechContext: Bool = false

    @State private var search = ""
    @State private var showingTermSheet = false
    @State private var editingTermID: UUID?
    @State private var draftTerm = ""
    @State private var draftAliases = ""
    @Environment(\.voxtTheme) private var theme

    private var trimmedSearch: String {
        search.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private var filteredTerms: [Term] {
        guard !trimmedSearch.isEmpty else { return model.settings.dictionary.terms }
        return model.settings.dictionary.terms.filter { t in
            t.term.localizedCaseInsensitiveContains(trimmedSearch)
                || t.aliases.contains { $0.localizedCaseInsensitiveContains(trimmedSearch) }
        }
    }

    private var engineDisplayName: String {
        model.speechDisplayName
    }

    private var contextCapability: SpeechContextCapability {
        model.speechContextCapability
    }

    private var contextBadgeText: String {
        switch contextCapability {
        case .supported, .sharedCap:
            return L("%@ supported", engineDisplayName)
        case .unsupported:
            return L("Unsupported")
        }
    }

    private var contextFooterText: String {
        switch contextCapability {
        case .supported:
            return L("Used during speech recognition by %@.", engineDisplayName)
        case .sharedCap(let bytes):
            return L("Used during speech recognition. %@ shares an %d-byte limit with your terms—keep it brief.", engineDisplayName, bytes)
        case .unsupported:
            return L("Not supported by %@. Saved here if you switch speech engines.", engineDisplayName)
        }
    }

    var body: some View {
        let dict = $model.settings.dictionary
        ScrollViewReader { proxy in
            Form {
                Section {
                    Toggle(L("Use the dictionary"), isOn: dict.enabled)
                        .disabled(model.isScopeLocked(.dictionary))
                        .accessibilityIdentifier("dictionary.enabled")
                } footer: {
                    if model.isScopeLocked(.dictionary), let notice = model.managedOrganizationNotice {
                        Text(notice)
                            .voxtText(.footnote)
                            .foregroundStyle(theme.colors.textSecondary.color)
                    }
                }

                Section {
                    if model.settings.dictionary.terms.isEmpty && trimmedSearch.isEmpty {
                        VStack(spacing: VoxtSpacing.sp3) {
                            Image(systemName: "text.book.closed")
                                .font(.system(size: 24, weight: .medium))
                                .foregroundStyle(theme.colors.textSecondary.color)
                            VStack(spacing: VoxtSpacing.sp1) {
                                Text(L("No terms yet"))
                                    .voxtText(.callout)
                                    .fontWeight(.semibold)
                                    .foregroundStyle(theme.colors.textPrimary.color)
                                Text(L("Add names, acronyms, or commonly misheard words like Voxt or Figma."))
                                    .voxtText(.footnote)
                                    .foregroundStyle(theme.colors.textSecondary.color)
                                    .multilineTextAlignment(.center)
                            }
                            Button {
                                openAddTermSheet()
                            } label: {
                                Label(L("Add term"), systemImage: "plus")
                            }
                            .buttonStyle(.voxt(.primary, size: .compact))
                            .accessibilityIdentifier("dictionary.addTermEmpty")
                        }
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, VoxtSpacing.sp4)
                    } else {
                        ForEach(filteredTerms) { t in
                            Button {
                                openEditTermSheet(t)
                            } label: {
                                HStack {
                                    VStack(alignment: .leading, spacing: 2) {
                                        Text(t.term)
                                            .voxtText(.body)
                                            .foregroundStyle(theme.colors.textPrimary.color)
                                        if !t.aliases.isEmpty {
                                            Text("← \(t.aliases.joined(separator: ", "))")
                                                .voxtText(.caption)
                                                .foregroundStyle(theme.colors.textSecondary.color)
                                        }
                                    }
                                    Spacer()
                                    Image(systemName: "chevron.right")
                                        .font(.system(size: 12, weight: .semibold))
                                        .foregroundStyle(theme.colors.textMuted.color)
                                }
                            }
                            .buttonStyle(.plain)
                            .disabled(model.isScopeLocked(.dictionary))
                        }
                        .onDelete(perform: deleteFilteredTerms)
                        .deleteDisabled(model.isScopeLocked(.dictionary))

                        Button {
                            openAddTermSheet()
                        } label: {
                            Label(L("Add term"), systemImage: "plus")
                                .voxtText(.body)
                                .foregroundStyle(theme.colors.textPrimary.color)
                        }
                        .disabled(model.isScopeLocked(.dictionary))
                        .accessibilityIdentifier("dictionary.addTerm")
                    }
                } header: {
                    HStack {
                        VoxtSectionHeader(L("Terms"))
                            .textCase(nil)
                        Spacer()
                        if !model.settings.dictionary.terms.isEmpty {
                            Text("\(model.settings.dictionary.terms.count)")
                                .voxtText(.caption)
                                .foregroundStyle(theme.colors.textSecondary.color)
                        }
                    }
                } footer: {
                    if !model.settings.dictionary.terms.isEmpty {
                        Text(L("Exact spellings and common mishearings, used by both speech recognition and cleanup."))
                            .voxtText(.footnote)
                            .foregroundStyle(theme.colors.textSecondary.color)
                    }
                }

                Section {
                    Toggle(isOn: dict.advancedEnabled) {
                        VoxtSettingRow(
                            title: L("Advanced"),
                            subtitle: L("Show speech context and cleanup rules.")
                        )
                    }
                    .accessibilityIdentifier("dictionary.advancedToggle")
                }

                if model.settings.dictionary.advancedEnabled {
                    Section {
                        VStack(alignment: .leading, spacing: VoxtSpacing.sp2) {
                            Text(L("Describe your domain and language mix to help recognition."))
                                .voxtText(.caption)
                                .foregroundStyle(theme.colors.textSecondary.color)

                            ZStack(alignment: .topLeading) {
                                if model.settings.dictionary.speechContext.isEmpty {
                                    Text(L("e.g., I work in product design and mix languages with terms like Figma, Sprint, and OKR."))
                                        .voxtText(.body)
                                        .foregroundStyle(theme.colors.textMuted.color)
                                        .padding(.top, 8)
                                        .padding(.leading, 5)
                                        .allowsHitTesting(false)
                                }
                                TextEditor(text: dict.speechContext)
                                    .voxtText(.body)
                                    .foregroundStyle(theme.colors.textPrimary.color)
                                    .frame(minHeight: 88)
                                    .accessibilityIdentifier("dictionary.speechContext")
                            }
                        }
                        .padding(.vertical, 2)
                    } header: {
                        HStack {
                            VoxtSectionHeader(L("Speech context"))
                                .textCase(nil)
                            Spacer()
                            Text(contextBadgeText)
                                .voxtText(.caption)
                                .foregroundStyle(theme.colors.textSecondary.color)
                        }
                    } footer: {
                        Text(contextFooterText)
                            .voxtText(.footnote)
                            .foregroundStyle(theme.colors.textSecondary.color)
                    }
                    .id("speechContextSection")

                    Section {
                        VStack(alignment: .leading, spacing: VoxtSpacing.sp2) {
                            Text(L("Fix context-specific words, numbers, or formatting after transcription."))
                                .voxtText(.caption)
                                .foregroundStyle(theme.colors.textSecondary.color)

                            ZStack(alignment: .topLeading) {
                                if model.settings.dictionary.notes.isEmpty {
                                    Text(
                                        L("- Write \"Latte\" when talking about coffee")
                                        + "\n"
                                        + L("- Use Arabic numerals for dates and amounts")
                                    )
                                        .voxtText(.body)
                                        .foregroundStyle(theme.colors.textMuted.color)
                                        .padding(.top, 8)
                                        .padding(.leading, 5)
                                        .allowsHitTesting(false)
                                }
                                TextEditor(text: dict.notes)
                                    .voxtText(.body)
                                    .foregroundStyle(theme.colors.textPrimary.color)
                                    .frame(minHeight: 112)
                                    .accessibilityIdentifier("dictionary.cleanupRules")
                            }
                        }
                        .padding(.vertical, 2)
                    } header: {
                        VoxtSectionHeader(L("Cleanup rules"))
                            .textCase(nil)
                    } footer: {
                        Text(L("Write rules in plain language (Markdown from Mac's Personal dictionary works too). Used only for cleanup, never sent to speech engines."))
                            .voxtText(.footnote)
                            .foregroundStyle(theme.colors.textSecondary.color)
                    }
                }
            }
            .voxtGroupedSurface()
            .searchable(text: $search, prompt: L("Search terms"))
            .navigationTitle(L("Dictionary"))
            .inlineTitle()
            .hideTabBarOnPush()
            .toolbar {
                ToolbarItem(placement: .primaryAction) {
                    Button {
                        openAddTermSheet()
                    } label: {
                        Image(systemName: "plus")
                    }
                    .accessibilityLabel(L("Add term"))
                    .accessibilityIdentifier("dictionary.toolbarAdd")
                }
            }
            .onAppear {
                if focusSpeechContext {
                    if !model.settings.dictionary.advancedEnabled {
                        model.settings.dictionary.advancedEnabled = true
                    }
                    DispatchQueue.main.async {
                        withAnimation(.easeInOut(duration: 0.25)) {
                            proxy.scrollTo("speechContextSection", anchor: .top)
                        }
                    }
                }
            }
            .sheet(isPresented: $showingTermSheet) {
                NavigationStack {
                    Form {
                        Section {
                            TextField(L("Term, as it must be written"), text: $draftTerm)
                                .accessibilityIdentifier("dictionary.sheet.term")
                            TextField(L("Heard as (comma-separated, optional)"), text: $draftAliases)
                                .accessibilityIdentifier("dictionary.sheet.aliases")
                        } footer: {
                            Text(L("Exact spellings and common mishearings, used by both speech recognition and cleanup."))
                                .voxtText(.footnote)
                                .foregroundStyle(theme.colors.textSecondary.color)
                        }
                    }
                    .voxtGroupedSurface()
                    .navigationTitle(editingTermID == nil ? L("Add term") : L("Edit term"))
                    #if os(iOS)
                    .navigationBarTitleDisplayMode(.inline)
                    #endif
                    .toolbar {
                        ToolbarItem(placement: .cancellationAction) {
                            Button(L("Cancel")) {
                                showingTermSheet = false
                            }
                        }
                        ToolbarItem(placement: .confirmationAction) {
                            Button(L("Save")) {
                                commitTermSheet()
                            }
                            .disabled(draftTerm.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                            .accessibilityIdentifier("dictionary.sheet.save")
                        }
                    }
                }
                .voxtThemed()
                .presentationDetents([.medium])
            }
        }
    }

    private func openAddTermSheet() {
        editingTermID = nil
        draftTerm = ""
        draftAliases = ""
        showingTermSheet = true
    }

    private func openEditTermSheet(_ existing: Term) {
        editingTermID = existing.id
        draftTerm = existing.term
        draftAliases = existing.aliases.joined(separator: ", ")
        showingTermSheet = true
    }

    private func commitTermSheet() {
        let cleanTerm = draftTerm.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleanTerm.isEmpty else { return }
        let heard = draftAliases
            .split(whereSeparator: { $0 == "," || $0 == "，" })
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        if let id = editingTermID,
           let idx = model.settings.dictionary.terms.firstIndex(where: { $0.id == id }) {
            model.settings.dictionary.terms[idx].term = cleanTerm
            model.settings.dictionary.terms[idx].aliases = heard
        } else {
            model.settings.dictionary.terms.append(Term(term: cleanTerm, aliases: heard))
        }
        showingTermSheet = false
    }

    private func deleteFilteredTerms(at offsets: IndexSet) {
        let idsToRemove = Set(offsets.compactMap { filteredTerms.indices.contains($0) ? filteredTerms[$0].id : nil })
        model.settings.dictionary.terms.removeAll { idsToRemove.contains($0.id) }
    }
}

/// Snippets: a spoken trigger that Transcribe replaces with its text.
struct SnippetSettings: View {
    @ObservedObject var model: AppModel
    @State private var trigger = ""
    @State private var text = ""
    @Environment(\.voxtTheme) private var theme

    var body: some View {
        Form {
            Section {
                TextField(L("Trigger, for example \"my address\""), text: $trigger)
                TextField(L("Text"), text: $text, axis: .vertical)
                    .lineLimit(2...6)
                Button(L("Add snippet")) {
                    model.settings.snippets.append(Snippet(trigger: trigger.trimmingCharacters(in: .whitespaces), text: text))
                    trigger = ""
                    text = ""
                }
                .disabled(trigger.trimmingCharacters(in: .whitespaces).isEmpty || text.isEmpty)
            } footer: {
                Text(L("When you say a trigger in Transcribe, Voxt puts in its text as you saved it."))
                    .voxtText(.footnote)
                    .foregroundStyle(theme.colors.textSecondary.color)
            }
            Section {
                ForEach(model.settings.snippets) { s in
                    VStack(alignment: .leading, spacing: VoxtSpacing.sp1) {
                        Text(s.trigger)
                            .voxtText(.body)
                            .foregroundStyle(theme.colors.textPrimary.color)
                        Text(s.text)
                            .voxtText(.caption)
                            .foregroundStyle(theme.colors.textSecondary.color)
                            .lineLimit(2)
                    }
                }
                .onDelete { offsets in
                    let valid = IndexSet(offsets.filter { model.settings.snippets.indices.contains($0) })
                    model.settings.snippets.remove(atOffsets: valid)
                }
            }
        }
        .voxtGroupedSurface()
        .navigationTitle(L("Snippets"))
        .inlineTitle()
        .hideTabBarOnPush()
    }
}
