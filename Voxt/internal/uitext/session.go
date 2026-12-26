package uitext

// The words of a session (the overlay, the answer card, the Try area):
// what it is doing, its feature, the group that matched, why its answer
// is in the card, its timings, the delivery, the target language.

import (
	"github.com/sgl-project/sglang-omni/Voxt/internal/appctx"
	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/deliver"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// DeliveryText says why a result was not inserted.
func DeliveryText(res deliver.Result, target proto.App) string {
	name := target.Name
	if name == "" {
		name = i18n.T("the app")
	}
	switch res.Reason {
	case deliver.ReasonNoAccess:
		return i18n.T("Allow Accessibility to insert results where you type.")
	case deliver.ReasonNotFront, deliver.ReasonNoTarget:
		return i18n.T("%s is no longer the frontmost app.", name)
	case deliver.ReasonNotEditable:
		return i18n.T("No text field is focused. Click where the text should go, then insert.")
	case deliver.ReasonSecure:
		return i18n.T("Voxt never types into password fields.")
	case deliver.ReasonFailed:
		return i18n.T("Could not insert: %v", res.Err)
	case deliver.ReasonUnconfirmed:
		return i18n.T("The text did not show up where you type. Press %s to paste it from the clipboard.", i18n.Keys("⌘V"))
	case deliver.ReasonSecureInput:
		if s := res.Paste.SecureInput; s != nil && s.Name != "" {
			return i18n.T("Secure input is on in %s and may block the keys Voxt sends. Press %s to paste the text from the clipboard.", s.Name, i18n.Keys("⌘V"))
		}
		return i18n.T("Secure input is on and may block the keys Voxt sends. Press %s to paste the text from the clipboard.", i18n.Keys("⌘V"))
	}
	return ""
}

// SceneLabel is the app enhancement group a session falls in, as the
// history and the pill's description say it: "Slack · Team chat"; ""
// for none.
func SceneLabel(s session.Snapshot) string {
	if s.Scene == nil || !s.Scene.Matched() {
		return ""
	}
	app := s.Target.Name
	if s.Scene.Source == appctx.SourceURL && s.Scene.Host != "" {
		app = s.Scene.Host // a website rule: the site, not the browser
	}
	if app == "" {
		return s.Scene.GroupName()
	}
	return app + " · " + s.Scene.GroupName()
}

// SceneShort is the group's name alone, as the pill shows it: the user
// knows which app they are in.
func SceneShort(s session.Snapshot) string {
	if s.Scene == nil || !s.Scene.Matched() {
		return ""
	}
	return s.Scene.GroupName()
}

// WorkingText says what a session does after recording (the loader's
// description).
func WorkingText(s session.Snapshot) string {
	return WorkingTextFor(i18n.CurrentTranslator(), s)
}

func WorkingTextFor(translator *i18n.Translator, s session.Snapshot) string {
	switch s.State {
	case session.Reading:
		return translator.T("Reading the selection…")
	case session.Composing:
		switch {
		case s.Kind == store.KindTranslate && s.Selection != "":
			return translator.T("Translating the selection…")
		case s.Kind == store.KindTranslate:
			return translator.T("Translating…")
		case s.Kind == store.KindRewrite && s.Selection != "":
			return translator.T("Rewriting the selection…")
		case s.Kind == store.KindRewrite:
			return translator.T("Writing…")
		}
		return translator.T("Cleaning up…")
	case session.Delivering:
		return translator.T("Inserting…")
	}
	return translator.T("Recognising…")
}

// WaitTextFor says what a session waits for (session.Snapshot.Waiting):
// the starting icon's accessibility label, and the pill's line for
// WaitMic until the live text comes; "" for nothing.
func WaitTextFor(translator *i18n.Translator, s session.Snapshot) string {
	switch {
	case s.Waiting == session.WaitMic && s.State == session.Recording:
		return translator.T("Starting the microphone…")
	case s.Waiting == session.WaitModel && (s.State == session.Recording || s.State == session.Recognizing):
		return translator.T("Loading the speech model…")
	}
	return ""
}

func KindTitle(k store.Kind) string {
	return KindTitleFor(i18n.CurrentTranslator(), k)
}

func KindTitleFor(translator *i18n.Translator, k store.Kind) string {
	switch k {
	case store.KindTranslate:
		return translator.T("Translate")
	case store.KindRewrite:
		return translator.T("Rewrite")
	}
	return translator.T("Transcribe")
}

// TargetLanguageLabel names a target language in the UI's language.
func TargetLanguageLabel(code string) string {
	return compose.LanguageName(code, i18n.Locale())
}

// WhyInCard says why a result is in the card and not in place, for
// Insert's tip ("" when the user asked for the card, or it went there
// for its length). name is the start app's: not being in front matters
// only for it (a selection made there, or VoxtNew in front).
func WhyInCard(r deliver.Reason, selection bool, name string) string {
	if name == "" {
		name = i18n.T("the app")
	}
	switch r {
	case deliver.ReasonNotFront, deliver.ReasonNoTarget:
		return i18n.T("%s is no longer in front. Switch back to insert there, or copy the text.", name)
	case deliver.ReasonNotEditable:
		if selection {
			return i18n.T("The selection in %s cannot be edited. Copy the result, or click where it should go and insert.", name)
		}
		return i18n.T("No text field is focused. Click where the text should go and insert, or copy it.")
	case deliver.ReasonSecure:
		return i18n.T("Voxt never types into password fields. Copy the text, or click another field and insert.")
	case deliver.ReasonNoAccess:
		return i18n.T("Allow Accessibility to insert results where you type.")
	case deliver.ReasonUnconfirmed:
		return i18n.T("The text did not show up where you type. Press %s to paste it from the clipboard, or insert it again.", i18n.Keys("⌘V"))
	case deliver.ReasonSecureInput:
		return i18n.T("Secure input is on in another app and may block the keys Voxt sends. Press %s to paste the text from the clipboard, or insert it again.", i18n.Keys("⌘V"))
	}
	return ""
}
