package main

import (
	"context"
	"fmt"
	"net/http"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/core"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/logs"
	"github.com/sgl-project/sglang-omni/Voxt/internal/providers"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// runPrefillCheck is providers.CheckPrefill; tests swap it for a fake.
var runPrefillCheck = providers.CheckPrefill

// checkPrefill finds out, in the background, whether language model setup
// p's server reads a prompt without answering, once a time for each server
// and only when it was not checked: the Transcribe page asks for its model's.
// A connection test that passes checks again (testProvider).
func (a *app) checkPrefill(p settings.Provider) {
	if p.ID == providers.ChatGPT || !p.PrefillUnchecked() {
		return
	}
	server := p.ID + "\x00" + p.PrefillServer()
	if a.prefillChecks[server] {
		return
	}
	if a.prefillChecks == nil {
		a.prefillChecks = map[string]bool{}
	}
	a.prefillChecks[server] = true
	keys, client, ring := a.keys, a.remoteHTTP.Load(), a.logs
	account := providers.Account(local.LLM, p.ID)
	a.async(func() {
		key := ""
		if keys != nil {
			key, _ = keys.Get(account) // a keyless server needs none; a missing key fails the check
		}
		a.checkPrefillWith(p, key, client, ring)
	})
}

// checkPrefillWith checks setup p's server with key (providers.CheckPrefill,
// off the main thread), logs what it found and keeps it in p's settings
// (Provider.Prefill) for Transcribe's Prefill while you speak. A check
// that cannot tell keeps nothing.
func (a *app) checkPrefillWith(p settings.Provider, key string, client *http.Client, ring *logs.Ring) {
	start := time.Now()
	ok, err := runPrefillCheck(context.Background(), p, key, client)
	level, msg := "info", fmt.Sprintf("prefill check of remote language model %s (model %s): ", p.ID, providers.Model(p))
	switch {
	case err != nil:
		level, msg = "warning", msg+"could not tell: "+providers.ErrorLog(err, key)
	case ok:
		msg += fmt.Sprintf("it reads a prompt without answering (%v)", time.Since(start).Round(time.Millisecond))
	default:
		msg += "it cannot"
	}
	if ring != nil {
		ring.Append(core.LogEntry{Time: time.Now(), Level: core.Severity(level), Source: "app", Message: msg})
	}
	if err != nil {
		return
	}
	found := settings.PrefillNo
	if ok {
		found = settings.PrefillYes
	}
	a.post(func() {
		a.updateSettings(func(s *settings.Settings) {
			for i := range s.Providers.LLM {
				if q := &s.Providers.LLM[i]; q.ID == p.ID && q.PrefillServer() == p.PrefillServer() {
					q.Prefill, q.PrefillFor = found, p.PrefillServer()
				}
			}
		})
	})
}

// transcribePrefill says whether the Transcribe language model is a
// remote setup whose server passed the prefill check; an unchecked one is
// checked in the background. Not a server on this Mac: the session sends
// it no prefills (they would share the GPU with the speech model).
func (a *app) transcribePrefill() bool {
	model, ok := a.featureModel(local.LLM, hotkey.Transcribe)
	if !ok {
		return false
	}
	p, ok := a.setupOf(local.LLM, model.ID)
	if !ok || p.ID != model.ID || providers.OnThisMac(p) {
		return false
	}
	if p.PrefillUnchecked() {
		a.checkPrefill(p)
		return false
	}
	return p.CanPrefill()
}
