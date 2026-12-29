package compose

import (
	"maps"
	"slices"
	"strings"
)

// buildFullPrompt sends the user's template as the custom system layer,
// with Transcribe's cleanup, scene and glossary layers when they apply (FB3).
func buildFullPrompt(in Input, set string, vars, flags map[string]string, full string) (Output, error) {
	render := func(name string, extra map[string]string) string {
		x := maps.Clone(flags)
		maps.Copy(x, extra)
		return Render(in.template(set, name), vars, x)
	}
	var parts, layers []string
	add := func(layer, text string) {
		text = strings.TrimSpace(text)
		if text == "" {
			return
		}
		parts = append(parts, text)
		layers = append(layers, layer)
	}
	add("custom", strings.TrimSpace(Render(full, vars, flags)))
	if in.Task == Transcribe && strings.TrimSpace(in.Before) != "" {
		add("before", render("before", nil))
	}
	if in.Task == Transcribe && in.Snippets {
		add("snippets", render("snippets", nil))
	}
	if in.Task == Transcribe && in.Cleanup {
		cleanup := render("cleanup", nil)
		if !hasRules(full, set, "cleanup") {
			add("cleanup", cleanup)
		}
	}
	dictionary := addDictionary(in, add)
	out := Output{Language: set}
	in.Glossary = in.glossary()
	g := Glossary(in.Glossary, in.Instruction+"\n"+in.Text+"\n"+in.Typed, set)
	if len(distinctTerms(in.Glossary)) <= GlossaryAllUpTo {
		if g != "" {
			add("glossary", render("glossary", map[string]string{"GLOSSARY": g}))
		}
	} else {
		add("glossary", render("glossary-user", nil))
		if g != "" {
			out.Glossary = wrap("glossary", g)
		}
	}
	if s := in.Scene; s != nil && strings.TrimSpace(s.AppName) != "" {
		add("scene", render("scene", map[string]string{"SCENE_PROMPT": Render(strings.TrimSpace(s.Prompt), vars, nil)}))
	}
	if in.Task == Transcribe && in.Cleanup {
		// note (luojiaxuan): a prompt edited from the built-in one already
		// ends with the example.
		example := render("example-transcribe", nil)
		_, body, _ := strings.Cut(example, "\n")
		if !hasRules(full, set, "example-transcribe") && !strings.Contains(full, body) {
			add("example", example)
		}
		if full != "" {
			add("custom-cleanup", render("cleanup-custom", nil))
		}
	}
	out.System, out.Layers, out.Dictionary = strings.Join(parts, "\n\n"), layers, dictionary
	if in.Task == Rewrite {
		for _, t := range in.Previous {
			out.History = append(out.History,
				Message{Role: "user", Content: RewriteMessage(t.Instruction, t.Selection, t.Typed)},
				Message{Role: "assistant", Content: t.Answer.reply(in.Answer)})
		}
		out.User = out.withGlossary(RewriteMessage(in.Instruction, in.Text, in.Typed))
	} else {
		out.User = out.withGlossary(userMessage(in))
		if input, answer, ok := Example(in); ok {
			out.History = []Message{{Role: "user", Content: UserMessage(input)}, {Role: "assistant", Content: answer}}
		}
	}
	return out, nil
}

// hasRules reports whether a user's prompt still has the first line of the
// built-in template name: set's, or the other script's, as the user may have
// edited the prompt before choosing a script.
func hasRules(full, set, name string) bool {
	sets := []string{set}
	if set != English {
		sets = []string{Chinese, TraditionalChinese}
	}
	return slices.ContainsFunc(sets, func(set string) bool {
		first, _, _ := strings.Cut(template(set, name), "\n")
		return strings.Contains(full, first)
	})
}
