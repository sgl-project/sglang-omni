package main

import (
	"bytes"
	"encoding/base64"
	"fmt"
	"io/fs"
	"log"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	famsettings "github.com/hehehai/actnowkit/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/actnow"
	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// familyValue is the family's value of a shared key ("" unset).
func familyValue(t *testing.T, a *app, key string) string {
	t.Helper()
	s, _, err := famsettings.Read(a.fam.Dir())
	if err != nil {
		t.Fatal(err)
	}
	v, _ := s.Get(key)
	return v
}

// TestNetworkSettings: the popups write the proxy and the download source,
// which the family's files follow, and a custom proxy is checked.
func TestNetworkSettings(t *testing.T) {
	a, _, tt := newTestApp(t)
	a.famStarted = true // familySettingsChanged writes the shared settings
	a.openURL(testLinkPrefix + "models/network")
	if a.shownPath() != "/settings/storage" {
		t.Fatalf("deep link: page %q", a.shownPath())
	}
	a.setProxyMode(proxyNone)
	if a.prefs.Network.Proxy != famsettings.ProxyDirect || familyValue(t, a, actnow.KeyProxy) != famsettings.ProxyDirect {
		t.Fatalf("no proxy saved %q, family's %q", a.prefs.Network.Proxy, familyValue(t, a, actnow.KeyProxy))
	}
	a.setDownloadSource(2)
	if a.prefs.Network.HFEndpoints != famsettings.EndpointsMirror || familyValue(t, a, actnow.KeyHFEndpoints) != famsettings.EndpointsMirror {
		t.Fatalf("source saved %q", a.prefs.Network.HFEndpoints)
	}
	a.setProxyMode(proxyCustom)
	frames(tt)
	if !a.netOpen || a.prefs.Network.Proxy != famsettings.ProxyDirect {
		t.Fatalf("Custom… open %v, proxy %q", a.netOpen, a.prefs.Network.Proxy)
	}
	a.netForm.proxyURL = "ftp://127.0.0.1:21"
	click(t, tt, "Save")
	if !a.netOpen || !has(tt, "Enter a proxy address that starts with http://, https:// or socks5://, such as http://127.0.0.1:7890.") {
		t.Fatalf("an ftp proxy was taken: %q", tt.Texts())
	}
	a.netForm.proxyURL = " socks5://127.0.0.1:1080 "
	click(t, tt, "Save")
	if a.netOpen || a.prefs.Network.Proxy != "socks5://127.0.0.1:1080" || familyValue(t, a, actnow.KeyProxy) != "socks5://127.0.0.1:1080" {
		t.Fatalf("saved: open %v %+v", a.netOpen, a.prefs.Network)
	}
	// An app that keeps its own proxy, which only the settings file says now, leaves the family's alone.
	a.updateSettings(func(s *settings.Settings) { s.Family.Follow = map[string]bool{actnow.KeyProxy: false} })
	a.setProxyMode(proxyNone)
	if a.prefs.Network.Proxy != famsettings.ProxyDirect || familyValue(t, a, actnow.KeyProxy) != "socks5://127.0.0.1:1080" {
		t.Errorf("own proxy %q, family's %q", a.prefs.Network.Proxy, familyValue(t, a, actnow.KeyProxy))
	}
	if got := a.fam.Effective(a.prefs, actnow.KeyProxy); got != famsettings.ProxyDirect {
		t.Errorf("effective %q", got)
	}
}

func TestNetworkRejectsProxyPassword(t *testing.T) {
	keys := &memKeys{m: map[string]string{}}
	useKeys(t, keys)
	a, _, tt := newTestApp(t)
	a.setProxyMode(proxyCustom)
	frames(tt)
	a.netForm.proxyURL = "http://fixture"
	a.netForm.proxyPassword = "bad\"password"
	before := a.prefs.Network
	click(t, tt, "Save")
	if !a.netOpen || a.netForm.proxyErr == "" {
		t.Fatalf("forbidden password closed the dialog: %+v", a.netForm)
	}
	if a.prefs.Network != before || a.settings.Get().Network != before {
		t.Fatalf("forbidden password changed settings: %+v", a.prefs.Network)
	}
	if len(keys.m) != 0 {
		t.Fatalf("forbidden password reached the Keychain: %v", keys.m)
	}
}

// TestProxyAuth: a custom proxy's user name and password, as Voxt 1.x's.
// The dialog has the two fields; with both set,
// downloads, the remote services' requests and their WebSockets carry
// them to a proxy that wants them, which answers 407 without. The
// password is in the Keychain ("proxy.<host>") and nowhere on disk or in
// the logs; a new host drops the old host's item, Automatic keeps them
// for later, and a restart reads them again.
func TestProxyAuth(t *testing.T) {
	const password = "Vx-proxy-pw-90417"
	keys := &memKeys{m: map[string]string{}}
	useKeys(t, keys)
	logFile := filepath.Join(t.TempDir(), "log")
	logOut, err := os.Create(logFile)
	if err != nil {
		t.Fatal(err)
	}
	log.SetOutput(logOut)
	t.Cleanup(func() { log.SetOutput(os.Stderr); logOut.Close() })
	want := "Basic " + base64.StdEncoding.EncodeToString([]byte("alice:"+password))
	proxy := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Proxy-Authorization") != want {
			w.Header().Set("Proxy-Authenticate", `Basic realm="proxy"`)
			w.WriteHeader(http.StatusProxyAuthRequired)
			return
		}
		fmt.Fprint(w, "ok "+r.URL.Host)
	}))
	t.Cleanup(proxy.Close)
	_, port, _ := net.SplitHostPort(strings.TrimPrefix(proxy.URL, "http://"))
	// statuses are the proxy's answers to a download, a remote service's
	// request and a WebSocket's handshake, through a's clients.
	statuses := func(a *app) [3]int {
		t.Helper()
		var out [3]int
		for i, client := range []*http.Client{a.networkFor(a.prefs).Client, a.remoteHTTP.Load(), asr.WSClient(a.remoteHTTP.Load())} {
			res, err := client.Get("http://service.example/v1/models")
			if err != nil {
				t.Fatalf("request %d: %v", i, err)
			}
			res.Body.Close()
			out[i] = res.StatusCode
		}
		return out
	}
	ok, refused := [3]int{200, 200, 200}, [3]int{407, 407, 407}

	dir := t.TempDir()
	a, _, tt := newTestAppIn(t, dir)
	a.famStarted = true // the proxy goes to the family's settings.json, which VoxtNew follows
	a.navigate("/settings/storage")
	a.openNetwork()
	frames(tt)
	if l := tt.AccessLabels(); !slices.Contains(l, "Proxy user name") || !slices.Contains(l, "Proxy password") {
		t.Fatalf("no user name or password field: %q", l)
	}
	a.netForm.proxyURL = proxy.URL
	for _, field := range []struct{ label, text string }{{"Proxy user name", "alice"}, {"Proxy password", password}} {
		if err := tt.Click(field.label); err != nil {
			t.Fatal(err)
		}
		tt.Type(field.text)
	}
	if a.netForm.proxyUser != "alice" || a.netForm.proxyPassword != password {
		t.Fatalf("typed %+v", a.netForm)
	}
	click(t, tt, "Save")
	if keys.m["proxy.127.0.0.1"] != password || a.prefs.Network.ProxyUser != "alice" || a.prefs.Network.ProxyAuthHost != "127.0.0.1" {
		t.Fatalf("saved %v, %+v", keys.m, a.prefs.Network)
	}
	if got := statuses(a); got != ok {
		t.Fatalf("with the user: %v", got)
	}

	// Only with both: no user name, no Proxy-Authorization.
	a.openNetwork()
	a.netForm.proxyUser = ""
	click(t, tt, "Save")
	if got := statuses(a); got != refused {
		t.Errorf("without a user name: %v", got)
	}

	readyModels(a) // the features' menus then do not read Automatic, as the dialog does
	// Another host: the old host's item goes.
	a.openNetwork()
	if a.netForm.proxyPassword != password {
		t.Fatalf("form %+v", a.netForm)
	}
	a.netForm.proxyURL, a.netForm.proxyUser = "http://localhost:"+port, "alice"
	click(t, tt, "Save")
	if _, old := keys.m["proxy.127.0.0.1"]; old || keys.m["proxy.localhost"] != password {
		t.Fatalf("keys %v", keys.m)
	}
	if got := statuses(a); got != ok {
		t.Errorf("on the new host: %v", got)
	}

	// Automatic keeps them; Custom shows them again.
	tt.SetSize(windowWidth, 2400)
	chooseOption(t, tt, "Proxy", "Automatic")
	chooseOption(t, tt, "Proxy", "Custom…")
	if a.netForm.proxyUser != "alice" || a.netForm.proxyPassword != password || keys.m["proxy.localhost"] != password {
		t.Fatalf("after Automatic: form %+v, keys %v", a.netForm, keys.m)
	}
	a.netForm.proxyURL = "http://localhost:" + port
	click(t, tt, "Save")

	// A restart reads the password from the Keychain.
	a.quit()
	a.lib.close()
	b, _, _ := newTestAppIn(t, dir)
	if got := statuses(b); got != ok {
		t.Errorf("after a restart: %v", got)
	}

	// The error a request shows names no password: the proxy is gone.
	proxy.Close()
	if _, err := b.remoteHTTP.Load().Get("http://service.example/v1/models"); err == nil || strings.Contains(err.Error(), password) {
		t.Errorf("error %v", err)
	}
	// Nowhere on disk (the settings, the family's settings.json, the
	// database) or in the logs.
	filepath.WalkDir(dir, func(path string, d fs.DirEntry, err error) error {
		if err == nil && !d.IsDir() {
			if raw, _ := os.ReadFile(path); bytes.Contains(raw, []byte(password)) {
				t.Errorf("%s has the password", path)
			}
		}
		return nil
	})
	for _, e := range b.logs.Tail(1000, "") {
		if strings.Contains(e.Message, password) {
			t.Errorf("log %q", e.Message)
		}
	}
	if raw, _ := os.ReadFile(logFile); bytes.Contains(raw, []byte(password)) || bytes.Contains(raw, []byte(want)) {
		t.Errorf("the Go log has the password: %s", raw)
	}
}
