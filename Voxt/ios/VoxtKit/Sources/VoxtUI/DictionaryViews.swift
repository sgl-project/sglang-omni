import SwiftUI
import VoxtDesign
import VoxtKit

/// The dictionary: notes for the language model and the terms speech
/// recognition should get right.
struct DictionarySettings: View {
    @ObservedObject var model: AppModel
    @State private var term = ""
    @State private var aliases = ""
    @Environment(\.voxtTheme) private var theme

    var body: some View {
        let dict = $model.settings.dictionary
        Form {
            Section {
                Toggle(L("Use the dictionary"), isOn: dict.enabled)
            }
            Section {
                TextEditor(text: dict.notes)
                    .voxtText(.body)
                    .foregroundStyle(theme.colors.textPrimary.color)
                    .frame(minHeight: 100)
            } header: {
                Text(L("Notes"))
            } footer: {
                Text(L("Who you are, the names and words you use: the language model reads these with every request."))
                    .voxtText(.footnote)
                    .foregroundStyle(theme.colors.textSecondary.color)
            }
            Section {
                TextField(L("Term, as it must be written"), text: $term)
                TextField(L("Heard as (comma-separated, optional)"), text: $aliases)
                Button(L("Add term")) {
                    let heard = aliases.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
                    model.settings.dictionary.terms.append(Term(term: term.trimmingCharacters(in: .whitespaces), aliases: heard))
                    term = ""
                    aliases = ""
                }
                .disabled(term.trimmingCharacters(in: .whitespaces).isEmpty)
            } header: {
                Text(L("Terms"))
            }
            Section {
                ForEach(model.settings.dictionary.terms) { t in
                    VStack(alignment: .leading, spacing: VoxtSpacing.sp1) {
                        Text(t.term)
                            .voxtText(.body)
                            .foregroundStyle(theme.colors.textPrimary.color)
                        if !t.aliases.isEmpty {
                            Text(t.aliases.joined(separator: ", "))
                                .voxtText(.caption)
                                .foregroundStyle(theme.colors.textSecondary.color)
                        }
                    }
                }
                .onDelete { offsets in
                    let valid = IndexSet(offsets.filter { model.settings.dictionary.terms.indices.contains($0) })
                    model.settings.dictionary.terms.remove(atOffsets: valid)
                }
            }
        }
        .voxtGroupedSurface()
        .navigationTitle(L("Dictionary"))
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
    }
}
