package main

import (
	"slices"
	"strings"

	famsettings "github.com/hehehai/actnowkit/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/actnow"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// The download sources, as the popup lists them (a list of URLs the settings
// file or another app set is a fourth, shown while it is the value).
var networkSources = []string{famsettings.EndpointsAuto, famsettings.EndpointsOfficial, famsettings.EndpointsMirror}

// openNetwork opens the Custom proxy dialog with the proxy in use.
func (a *app) openNetwork() {
	a.netForm = networkForm{proxyUser: a.prefs.Network.ProxyUser}
	if secret := a.proxyPassword.Load(); secret != nil && secret.host == a.prefs.Network.ProxyAuthHost {
		a.netForm.proxyPassword = secret.password
	}
	if proxy := a.fam.Effective(a.prefs, actnow.KeyProxy); proxyModeOf(proxy) == proxyCustom {
		a.netForm.proxyURL = proxy
	}
	a.netWas, a.netOpen = a.netForm, true
}

func proxyModeOf(proxy string) int {
	switch proxy {
	case famsettings.ProxyAuto:
		return proxyAuto
	case famsettings.ProxyDirect:
		return proxyNone
	}
	return proxyCustom
}

// storageNetworkModel is Proxy and Download models from in Settings → History and storage.
func (a *app) storageNetworkModel() settingsStorageNetworkViewState {
	if a.fam == nil {
		return buildStorageNetworkViewState(i18n.CurrentTranslator(), "", "")
	}
	return buildStorageNetworkViewState(i18n.CurrentTranslator(), a.fam.Effective(a.prefs, actnow.KeyProxy), a.fam.Effective(a.prefs, actnow.KeyHFEndpoints))
}

func (a *app) setProxyMode(mode int) {
	switch mode {
	case proxyCustom:
		a.openNetwork()
	case proxyNone:
		a.setNetwork(actnow.KeyProxy, famsettings.ProxyDirect)
	default:
		a.setNetwork(actnow.KeyProxy, famsettings.ProxyAuto)
	}
}

func (a *app) setDownloadSource(source int) {
	if source < len(networkSources) {
		a.setNetwork(actnow.KeyHFEndpoints, networkSources[source])
	}
}

// setNetwork makes value Voxt's own for key, and drops the note that
// another app's differs.
func (a *app) setNetwork(key, value string) {
	a.updateSettings(func(s *settings.Settings) {
		actnow.SetOwn(s, key, value)
		s.Family.Conflicts = slices.DeleteFunc(slices.Clone(s.Family.Conflicts), func(k string) bool { return k == key })
	})
}

func networkProxyValueFor(form networkForm) (string, string) {
	proxy, err := famsettings.Normalize(actnow.KeyProxy, form.proxyURL)
	if err != nil || proxyModeOf(proxy) != proxyCustom {
		return "", "proxy"
	}
	if strings.ContainsAny(form.proxyPassword, "\"\\\n\r") { // what the Keychain's security tool cannot take (internal/secrets)
		return "", "password"
	}
	return proxy, ""
}

// saveNetwork checks the form and makes it Voxt's proxy; it reports whether it did.
func (a *app) saveNetwork() bool {
	f := &a.netForm
	proxy, problem := networkProxyValueFor(*f)
	if problem != "" {
		f.proxyErr = networkProxyProblemTextFor(i18n.CurrentTranslator(), problem)
		return false
	}
	a.setNetwork(actnow.KeyProxy, proxy)
	a.saveProxyAuth(proxyHost(proxy), strings.TrimSpace(f.proxyUser), strings.TrimSpace(f.proxyPassword)) // models_proxy_auth.go
	return true
}

func (a *app) closeNetwork() { a.netOpen = false }

func networkProxyProblemTextFor(translator *i18n.Translator, code string) string {
	if code == "password" {
		return translator.T("The password cannot have quotes, backslashes or line breaks.")
	}
	return translator.T("Enter a proxy address that starts with http://, https:// or socks5://, such as http://127.0.0.1:7890.")
}
