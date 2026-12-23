package main

import (
	"encoding/json"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

// The summary is for display only. Keep the original arguments available
// even when a tool supplies a plausible but incomplete description.
func (v *taskAskViewState) describeTool(translator *i18n.Translator, step harness.Step, args taskStepArgs) {
	v.ToolDetails = true
	v.Command = plainText(step.Input)
	v.Sentence = translator.T("It wants to use %s", requestLabel(step.Tool))
	v.Where = translator.T("The effect is unknown. Check the details before allowing.")
	target := requestLabel(args.Target)
	switch step.Tool {
	case "plugin_manager":
		v.Sentence = translator.T("It wants to use the plugin manager")
		switch {
		case step.ListsPlugins():
			v.Sentence = translator.T("It wants to check the plugin list")
			v.Where = translator.T("This lists plugins without installing or changing them.")
		case args.Action == "install_bundle" && target != "":
			v.Sentence = translator.T("It wants to install %s", target)
			v.Where = translator.T("Installed plugins can run code outside the task folder.")
		case args.Action == "remove_bundle" && target != "":
			v.Sentence = translator.T("It wants to uninstall %s", target)
			v.Where = translator.T("This changes which plugins are available to other tasks.")
		case (args.Action == "set_plugin" || args.Action == "set_bundle") && target != "" && args.Enabled != nil:
			if *args.Enabled {
				v.Sentence = translator.T("It wants to enable %s", target)
			} else {
				v.Sentence = translator.T("It wants to disable %s", target)
			}
			v.Where = translator.T("This changes which plugins are available to other tasks.")
		default:
			v.addAction(translator, args)
		}
	case "send_email", "send_mail":
		v.Sentence = translator.T("It wants to send an email")
		if to := mailRecipients(args.To); to != "" {
			v.Sentence = translator.T("It wants to send an email to %s", requestLabel(to))
		}
		if cc := mailRecipients(args.CC); cc != "" {
			v.Sentence = translator.T("%s · Cc: %s", v.Sentence, requestLabel(cc))
		}
		if bcc := mailRecipients(args.BCC); bcc != "" {
			v.Sentence = translator.T("%s · Bcc: %s", v.Sentence, requestLabel(bcc))
		}
		v.Where = translator.T("Allowing sends the message immediately. Check all recipients and the content.")
	case "read", "read_image":
		if args.FilePath != "" {
			v.Sentence = translator.T("It wants to read %s", requestLabel(args.FilePath))
			v.Where = translator.T("The contents will be available to this task.")
		}
	case "web_fetch":
		if args.URL != "" {
			v.Sentence = translator.T("It wants to open %s", requestLabel(args.URL))
			v.Where = translator.T("This sends a request to the website.")
		}
	case "web_search":
		if args.Query != "" {
			v.Sentence = translator.T("It wants to search the web for %s", requestLabel(args.Query))
			v.Where = translator.T("This sends the search terms to a search service.")
		}
	case "apply_patch":
		v.Sentence = translator.T("It wants to edit files")
		v.Where = translator.T("The patch can add, change or delete files.")
	default:
		v.addAction(translator, args)
	}
}

func (v *taskAskViewState) addAction(translator *i18n.Translator, args taskStepArgs) {
	if args.Action != "" {
		v.Sentence = translator.T("%s · %s", v.Sentence, requestLabel(args.Action))
	}
	if args.Target != "" {
		v.Sentence = translator.T("%s · %s", v.Sentence, requestLabel(args.Target))
	}
}

func requestLabel(s string) string {
	r := []rune(plainText(strings.ReplaceAll(s, "\n", `\n`)))
	if len(r) > 96 {
		return string(r[:64]) + "…" + string(r[len(r)-24:])
	}
	return string(r)
}

func mailRecipients(raw json.RawMessage) string {
	var one string
	if json.Unmarshal(raw, &one) == nil {
		return one
	}
	var many []string
	if json.Unmarshal(raw, &many) == nil {
		return strings.Join(many, ", ")
	}
	return ""
}
