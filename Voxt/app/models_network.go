package main

// The Custom… proxy of Settings → History and storage. Its credentials stay
// in networkForm, which is local widget state and never enters a fixture.

import (
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

// The proxy's modes, as the popup lists them.
const (
	proxyAuto = iota
	proxyNone
	proxyCustom
)

// networkForm is the dialog's fields.
type networkForm struct {
	proxyURL string
	proxyErr string
	// proxyUser and proxyPassword are those saved until changed.
	proxyUser, proxyPassword string
}

func networkDialog(c *ui.Context, state *modelsNetworkViewState, actions modelsActions, local *modelsLocalUI) {
	if !local.netOpen {
		return
	}
	t := c.Theme()
	form := &local.netForm
	open := true
	if dialogFrame(c, "net-dlg", &open, i18n.T("Custom proxy"), i18n.T("How model downloads reach Hugging Face"), 540, func() {
		ui.TextInput(c.Key("net-proxy-url"), &form.proxyURL).AutoFocus().Label(i18n.T("Proxy address")).Placeholder("http://127.0.0.1:7890").Font("monospace").Width(px(t, 320))
		ui.TextInput(c.Key("net-proxy-user"), &form.proxyUser).Label(i18n.T("Proxy user name")).Placeholder(i18n.T("User name (optional)")).Width(px(t, 320))
		ui.TextInput(c.Key("net-proxy-password"), &form.proxyPassword).Password().Label(i18n.T("Proxy password")).Placeholder(i18n.T("Password (optional)")).Width(px(t, 320))
		caption(c, i18n.Platform("The password is kept in the Keychain.", "The password is kept in the Credential Manager."))
		if state.ProxyError != "" {
			caption(c, state.ProxyError).TextColor(t.Danger)
		}
	}, func() {
		ui.Spacer(c)
		if ui.Button(c.Key("net-cancel"), i18n.T("Cancel")).Clicked() {
			open = false
		}
		if primaryButton(c.Key("net-save"), i18n.T("Save")).Clicked() && actions.saveNetwork() {
			open = false
		}
	}).Dismissed() && local.netForm != local.netWas {
		open = true // a stray click or Escape: keep what was typed
	}
	if !open {
		actions.closeNetwork()
	}
}
