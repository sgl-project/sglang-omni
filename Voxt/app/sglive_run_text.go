package main

import (
	"errors"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/sglive"
)

// A run ends once. Its notice and the page each translate the reason when shown.
type sgliveRunReason uint8

const (
	sgliveStartingUp sgliveRunReason = iota + 1
	sgliveVoxtUpdated
	sglivePermissionsUnread
	sgliveKeyUnread
	sgliveStartTimeout
	sgliveUnexpectedExit
	sgliveStartFailed
)

// sgliveTroubleOf keeps only what the user needs to know. The log has the rest.
func sgliveTroubleOf(err error) *sgliveTrouble {
	var missing sgliveMissing
	var reason sgliveRunReason
	switch {
	case err == nil, errors.Is(err, sglive.ErrClosed):
		return nil
	case errors.As(err, &missing):
		return &sgliveTrouble{missing: string(missing), action: actionSGLive}
	case errors.Is(err, errSGLiveUpdated):
		return &sgliveTrouble{reason: sgliveVoxtUpdated}
	case errors.Is(err, errSGLiveUnread):
		reason = sglivePermissionsUnread
	case errors.Is(err, errSGLiveKey):
		reason = sgliveKeyUnread
	case errors.Is(err, sglive.ErrNotReady):
		reason = sgliveStartTimeout
	case errors.Is(err, errSGLiveWasOpen):
		reason = sgliveUnexpectedExit
	default:
		reason = sgliveStartFailed
	}
	return &sgliveTrouble{failed: true, action: actionSGLiveAgain, reason: reason}
}

func (r sgliveRunReason) text(translator *i18n.Translator) string {
	switch r {
	case sgliveStartingUp:
		return translator.T("SGLive is starting…")
	case sgliveVoxtUpdated:
		return translator.T("Voxt was updated. Quit and reopen Voxt, then open SGLive.")
	case sglivePermissionsUnread:
		return translator.T("SGLive did not start, because Voxt could not read which permissions it has. Try again.")
	case sgliveKeyUnread:
		return translator.T("SGLive did not start, because Voxt could not read the model's key from the Keychain.")
	case sgliveStartTimeout:
		return translator.T("SGLive took too long to start. Try again.")
	case sgliveUnexpectedExit:
		return translator.T("SGLive ended unexpectedly. What it was doing may be half done.")
	case sgliveStartFailed:
		return translator.T("SGLive could not start. The Logs page has the details.")
	}
	return ""
}

func sglivePermissionProblem(translator *i18n.Translator, view sgliveView) string {
	name := buildSGLivePermission(translator, view).Title
	if view.Phase == sgliveStarting {
		return translator.T("SGLive needs the permission “%s”. Allow Voxt in System Settings → Privacy & Security, and SGLive goes on by itself.", name)
	}
	return translator.T("SGLive did not start, because Voxt does not have the permission “%s”. Allow Voxt in System Settings → Privacy & Security, then try again. If that does not help, quit and reopen Voxt.", name)
}

func (t *sgliveTrouble) notice() sessionNotice {
	if t.missing != "" {
		return sglivePermissionNotice(t.missing)
	}
	n := sessionNotice{text: t.text, action: t.action, hold: 2 * noticeTime}
	if t.reason != 0 {
		n.localize = t.reason.text
	}
	return n
}

func sglivePermissionNotice(permission string) sessionNotice {
	return sessionNotice{
		action: actionSGLive, hold: 2 * noticeTime,
		localize: func(translator *i18n.Translator) string {
			name := buildSGLivePermission(translator, sgliveView{Missing: permission}).Title
			return translator.T("SGLive needs the permission “%s”.", name)
		},
	}
}
