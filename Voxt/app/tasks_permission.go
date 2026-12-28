package main

import (
	"encoding/json"
	"net/url"
	"regexp"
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
	v.Where = translator.T("Voxt cannot tell what this will do. If you are unsure, choose Don’t allow.")
	target := requestLabel(args.Target)
	switch step.Tool {
	case "cua_run_code":
		v.Sentence = translator.T("Let the task operate apps on this Mac?")
		v.Where = translator.T("This can let the task see window contents, click buttons and type in apps you authorize.")
		v.Impact = translator.T("This request may include several actions. Check which apps and accounts are involved.")
	case "plugin_manager":
		v.Sentence = translator.T("It wants to use the plugin manager")
		switch {
		case step.ListsPlugins():
			v.Sentence = translator.T("It wants to check the plugin list")
			v.Where = translator.T("This lists plugins without installing or changing them.")
		case args.Action == "list_bundles":
			v.Sentence = translator.T("Check available plugin packages?")
			v.Where = translator.T("The task is looking for extra tools. Listing packages does not install them.")
		case args.Action == "list_version_exemptions":
			v.Sentence = translator.T("Check plugin compatibility exceptions?")
			v.Where = translator.T("This lists plugins allowed to run despite a version mismatch.")
		case args.Action == "set_version_exemption" && target != "" && args.Enabled != nil && args.RuntimeVersion != "":
			v.Sentence = translator.T("Change compatibility settings for %s?", target)
			v.Where = translator.T("Harness version: %s", requestLabel(args.RuntimeVersion))
			if *args.Enabled {
				v.Warning = translator.T("This lets an incompatible plugin run in future sessions. It may cause crashes or data loss.")
				v.Confirm = translator.T("Allow exception")
			} else {
				v.Impact = translator.T("The plugin will have to pass the version check again.")
				v.Confirm = translator.T("Remove exception")
			}
		case args.Action == "install_bundle" && target != "":
			v.Sentence = translator.T("It wants to install %s", target)
			v.Where = translator.T("Installed plugins can run code outside the task folder.")
			v.Impact = translator.T("Installation affects future tasks. You may need to restart Harness before the plugin works.")
			v.Confirm = translator.T("Install plugin")
		case args.Action == "remove_bundle" && target != "":
			v.Sentence = translator.T("It wants to uninstall %s", target)
			v.Confirm = translator.T("Uninstall plugin")
			v.Where = translator.T("This changes which plugins are available to other tasks.")
		case (args.Action == "set_plugin" || args.Action == "set_bundle") && target != "" && args.Enabled != nil:
			if *args.Enabled {
				v.Sentence = translator.T("It wants to enable %s", target)
				v.Confirm = translator.T("Enable plugin")
			} else {
				v.Sentence = translator.T("It wants to disable %s", target)
				v.Confirm = translator.T("Disable plugin")
			}
			v.Where = translator.T("This changes which plugins are available to other tasks.")
		default:
			v.addAction(translator, args)
		}
		if args.Action == "install_bundle" && len(args.ApprovedBuilds) > 0 {
			var packages []string
			if err := json.Unmarshal(args.ApprovedBuilds, &packages); err != nil || len(packages) > 0 {
				v.Warning = translator.T("This also saves permission to run installation scripts for these packages in future tasks.")
				v.Confirm = translator.T("Trust scripts and install")
				if err == nil {
					for i, name := range packages {
						packages[i] = plainText(strings.ReplaceAll(name, "\n", `\n`))
					}
					v.Impact = translator.T("Packages: %s", strings.Join(packages, ", "))
				}
			}
		}
	case "send_email", "send_mail":
		v.Confirm = translator.T("Allow this action")
		v.Sentence = translator.T("It wants to send an email")
		to, toOK := mailRecipients(args.To)
		cc, ccOK := mailRecipients(args.CC)
		bcc, bccOK := mailRecipients(args.BCC)
		if to != "" {
			v.Sentence = translator.T("It wants to send an email to %s", to)
		}
		if cc != "" {
			v.Sentence = translator.T("%s · Cc: %s", v.Sentence, cc)
		}
		if bcc != "" {
			v.Sentence = translator.T("%s · Bcc: %s", v.Sentence, bcc)
		}
		v.Where = ""
		if args.Subject != "" {
			v.Impact = translator.T("Subject: %s", plainText(strings.ReplaceAll(args.Subject, "\n", `\n`)))
		}
		if to == "" || !toOK || !ccOK || !bccOK {
			v.Where = translator.T("Voxt could not verify the recipient list. Check the request details first.")
		}
		v.Mail = &taskMailDraft{To: to, CC: cc, BCC: bcc, Subject: plainText(args.Subject), Body: plainText(args.Body)}
		if strings.TrimSpace(args.Body) != "" {
			v.addPreview(translator.T("Email body"), plainText(args.Body))
		} else {
			v.addPreview(translator.T("Email body"), translator.T("No preview available. Check the request details before sending."))
		}
	case "glob", "grep":
		v.Sentence = translator.T("Search for files matching %s?", requestLabel(args.Pattern))
		if step.Tool == "grep" {
			v.Sentence = translator.T("Search file contents for %s?", requestLabel(args.Pattern))
		}
		if args.Pattern == "" {
			v.Sentence = translator.T("Search local files?")
		}
		v.Where = translator.T("Search results may be sent to the model used by this task.")
		if args.FilePath != "" {
			v.Impact = translator.T("Search location: %s", requestLabel(args.FilePath))
		}
	case "read", "read_image":
		if args.FilePath != "" {
			v.Sentence = translator.T("It wants to read %s", requestLabel(args.FilePath))
			v.Where = translator.T("File contents may be sent to the model used by this task.")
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

func mailRecipients(raw json.RawMessage) (string, bool) {
	if len(raw) == 0 {
		return "", true
	}
	var many []string
	if json.Unmarshal(raw, &many) != nil {
		var one string
		if json.Unmarshal(raw, &one) != nil {
			return "", false
		}
		many = []string{one}
	}
	for i, address := range many {
		if strings.TrimSpace(address) == "" {
			return "", false
		}
		many[i] = plainText(strings.ReplaceAll(strings.TrimSpace(address), "\n", `\n`))
	}
	return strings.Join(many, ", "), true
}

func (v *taskAskViewState) addPreview(label, text string) {
	field := taskPreviewField{Label: label, Text: text}
	lines, chars := 1, 0
	for i, r := range text {
		if chars == 150 || (r == '\n' && lines == 4) {
			field.Short = text[:i] + "…"
			break
		}
		if r == '\n' {
			lines++
		}
		chars++
	}
	v.Preview = append(v.Preview, field)
}

// Recognize only complete, simple commands for display. Never infer the
// effects of a pipeline or a script from its first word or its description.
var simpleTaskCommand = regexp.MustCompile(`^[a-z]+( +[-./_\p{L}\p{N}]+){1,2}$`)

func commandPurpose(translator *i18n.Translator, command string) string {
	fallback := translator.T("Voxt cannot confirm what this command will do. If unsure, choose Don’t allow.")
	if !simpleTaskCommand.MatchString(command) {
		return fallback
	}
	parts := strings.Fields(command)
	if len(parts) == 3 && parts[0] == "rm" && !strings.HasPrefix(parts[2], "-") {
		switch parts[1] {
		case "-r", "-R", "-rf", "-fr", "-Rf", "-fR":
			return translator.T("Delete %s and everything inside it without moving it to the Trash?", parts[2])
		}
	}
	for _, path := range parts[1:] {
		if strings.HasPrefix(path, "-") {
			return fallback
		}
	}
	if len(parts) == 2 {
		switch parts[0] {
		case "rm":
			return translator.T("Delete %s without moving it to the Trash?", parts[1])
		case "mkdir":
			return translator.T("Create the folder %s?", parts[1])
		case "cat":
			return translator.T("Read the contents of %s?", parts[1])
		case "ls":
			return translator.T("List files at %s?", parts[1])
		case "open":
			return translator.T("Open %s in an app?", parts[1])
		}
	} else {
		switch parts[0] {
		case "cp":
			return translator.T("Copy %s to %s? This may overwrite an existing file.", parts[1], parts[2])
		case "mv":
			return translator.T("Move or rename %s to %s? This may overwrite an existing file.", parts[1], parts[2])
		}
	}

	return fallback
}

// Use only the proposed arguments. Reading the original requires approval.
func (v *taskAskViewState) describeFile(translator *i18n.Translator, step harness.Step, args taskStepArgs) {
	v.File = true
	v.ToolDetails = true
	v.Command = plainText(step.Input)
	content := args.Content
	label := translator.T("Proposed file contents")
	v.Impact = translator.T("If the file already exists, this can replace all of its contents.")
	if step.Tool == "edit" {
		content = args.NewString
		label = translator.T("Replacement text")
		v.Impact = translator.T("This changes text in the named file.")
		if args.ReplaceAll {
			v.Impact = translator.T("This changes every matching occurrence in this file.")
		}
		if args.OldString != "" {
			v.addPreview(translator.T("Text to find"), plainText(args.OldString))
		}
	}
	if content == nil {
		v.addPreview(label, translator.T("No preview available. Check the request details before allowing."))
		return
	}
	if *content == "" {
		if step.Tool == "write" {
			v.Impact = translator.T("The new file will be empty. Any existing contents will be erased.")
		} else if args.ReplaceAll {
			v.Impact = translator.T("This removes every match from the file.")
		} else {
			v.Impact = translator.T("This removes the matched text from the file.")
		}
		return
	}
	text := plainText(*content)
	if strings.TrimSpace(*content) == "" {
		text = translator.T("Only whitespace. Check the request details for the exact characters.")
	}
	v.addPreview(label, text)
}

func (v *taskAskViewState) describeComputer(translator *i18n.Translator, ask harness.Ask, args taskStepArgs) {
	v.ToolDetails = true
	v.Command = plainText(ask.Step.Input)
	target := plainText(strings.ReplaceAll(args.App, "\n", `\n`))
	switch target {
	case "com.apple.Safari":
		target = "Safari"
	case "com.google.Chrome":
		target = "Google Chrome"
	case "com.apple.mail":
		target = translator.T("Apple Mail")
	case "com.apple.iCal":
		target = translator.T("Apple Calendar")
	}
	if ask.ComputerConsent != "voxt-action" {
		v.Sentence = translator.T("Allow app access for this task session?")
		v.Where = translator.T("The helper can view and control the app below until this session ends. Actions still need approval unless covered by a read grant.")
		first, _, _ := strings.Cut(ask.ComputerConsent, "\n")
		name := strings.TrimSuffix(strings.TrimPrefix(first, "Allow computer use to launch if needed, read, capture, and control "), "?")
		v.Impact = translator.T("App to control: %s", plainText(name))
		v.Command = plainText(ask.ComputerConsent) + "\n" + v.Command
		v.Confirm = translator.T("Allow for session")
		return
	}
	v.Where = translator.T("The app’s response may be sent to your task model.")
	v.Confirm = translator.T("Allow this action")
	switch args.Action {
	case "read":
		v.Sentence = translator.T("Read the controls and text in %s?", target)
	case "fill":
		v.Sentence = translator.T("Replace the field contents in %s?", target)
		v.addPreview(translator.T("Text to enter"), plainText(args.Value))
	case "invoke":
		v.Sentence = translator.T("Activate a control in %s?", target)
		v.Warning = translator.T("This could send or submit information immediately. Check the target in the app before allowing.")
	}
	if args.Element != "" {
		v.Where += "\n" + translator.T("Control ID: %s", requestLabel(args.Element))
	}
	v.Impact = translator.T("The task says its goal is “%s”.", requestLabel(args.Description))
}

func (v *taskAskViewState) describeBrowser(translator *i18n.Translator, step harness.Step, args taskStepArgs) {
	v.ToolDetails = true
	v.Command = plainText(step.Input)
	v.Where = plainText(strings.ReplaceAll(args.URL, "\n", `\n`))
	v.Confirm = translator.T("Allow this action")
	if strings.TrimSpace(args.Description) != "" {
		v.Impact = translator.T("The task says its goal is “%s”.", requestLabel(args.Description))
	}
	label := plainText(strings.ReplaceAll(args.Label, "\n", `\n`))
	switch args.Action {
	case "open":
		v.Sentence = translator.T("Open this page in a separate background Chrome browser?")
	case "read":
		v.Sentence = translator.T("Share this page’s text and controls with your task model?")
		if id := taskVideoID(taskSourceURL(args.URL)); id != "" && taskVideoSite(id) == "Bilibili" {
			v.Sentence = translator.T("Share this page’s text and controls with your task model and load its thumbnail from Bilibili?")
		} else if id != "" {
			v.Sentence = translator.T("Share this page’s text and controls with your task model and load its thumbnail from YouTube?")
		}
	case "fill":
		v.Sentence = translator.T("Fill in “%s” on this page?", label)
		v.addPreview(translator.T("Text to enter"), plainText(args.Value))
	case "click":
		v.Sentence = translator.T("Click “%s” on this page?", label)
		v.Warning = translator.T("This could send or submit information immediately. Check the target in the app before allowing.")
	}
	if strings.HasPrefix(strings.ToLower(strings.TrimSpace(args.URL)), "http:") {
		v.Warning = strings.TrimSpace(translator.T("This HTTP connection is not encrypted.") + " " + v.Warning)
	}
}

func (v *taskAskViewState) describeMailBrowser(translator *i18n.Translator, ask harness.Ask) {
	saved := ask.Account != "" && !strings.Contains(ask.Account, ":") // not "once:" or "chrome:"
	if ask.Op == "sign_in" {
		// The window can be on another site by now, such as one that signs in for many.
		host := ask.Origin
		if u, err := url.Parse(ask.Origin); err == nil {
			host = u.Hostname()
		}
		v.SignIn = true
		v.Sentence = translator.T("Sign in to %s", plainText(host))
		v.Where = v.Where + "\n" + translator.T("Open a separate Chrome window to sign in. Your usual browser stays separate.")
		v.Impact = translator.T("Uses the sign-in saved on this Mac.")
		v.Confirm = translator.T("Sign in")
		if strings.HasPrefix(ask.Account, "chrome:") {
			// The button shows the page. The task alone knows what it saw there, such as an account without a mailbox.
			v.Impact, v.Where = "", plainText(ask.Origin)+"\n"+translator.T("Sign in using Chrome, then come back here. Do not put passwords or verification codes in the chat.")
			if ask.Stage != "ask" {
				v.Confirm = translator.T("I’ve signed in")
			}
			if d := requestLabel(oneLine(stepArgs(ask.Step).Description)); d != "" {
				v.Where += "\n" + translator.T("The task says its goal is “%s”.", d)
			}
		} else if ask.Stage != "ask" {
			v.Impact = ""
			v.Where = plainText(ask.Origin) + "\n" + translator.T("Sign in using Chrome, then come back here. Do not put passwords or verification codes in the chat.")
			v.Confirm = translator.T("I’ve signed in")
			if ask.Stage == "again" {
				v.Warning = translator.T("The page still asks to sign in. Finish it in the Chrome window, then try again.")
			}
		} else if !saved {
			v.Impact = translator.T("If you choose to be remembered, later tasks can use this sign-in without this window. They still ask before they use a new site. You can forget it in the settings.") + "\n" +
				translator.T("If not, the task’s browser opens only this site until the turn ends.")
			v.OfferMore = translator.T("Sign in and remember on this Mac")
		}
	} else if saved && (ask.Op == "open" || ask.Op == "read") {
		v.Where += "\n" + translator.T("Uses the sign-in saved on this Mac.")
	} else if strings.HasPrefix(ask.Account, "chrome:") && (ask.Op == "open" || ask.Op == "read" || ask.Verdict.Offer) {
		if u, err := url.Parse(ask.Origin); err == nil && ask.Op == "open" {
			v.Sentence = translator.T("Open %s in your own Chrome?", plainText(u.Hostname()))
		}
		v.Where += "\n" + translator.T("Uses a background tab in your Chrome, as whoever is signed in there. Click or type there to take over.")
	} else if m := ask.Mail; m != nil {
		v.Mail = &taskMailDraft{From: m.From, To: plainText(m.To), CC: plainText(m.CC), BCC: plainText(m.BCC), Subject: plainText(m.Subject), Body: plainText(m.Body)}
		v.Sentence = translator.T("Send this email?")
		v.Warning = ""
		v.Impact = ""
	}
}
