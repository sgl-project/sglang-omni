package winsound

// SAPI 5 (sapi.h). One voice per answer. Keep the COM apartment and every
// operation, including cancellation, on the same thread. No shell, temporary
// audio file, network request or registry change is involved in playback.

import (
	"context"
	"errors"
	"fmt"
	"runtime"
	"strings"
	"syscall"
	"unicode"
	"unsafe"

	"golang.org/x/sys/windows"
)

var createSpeechCOM = windows.NewLazySystemDLL("ole32.dll").NewProc("CoCreateInstance")

type speechObject struct{ table *[38]uintptr }

func newSpeechObject(class, iface string) (*speechObject, error) {
	clsid, err := windows.GUIDFromString(class)
	if err != nil {
		return nil, err
	}
	iid, err := windows.GUIDFromString(iface)
	if err != nil {
		return nil, err
	}
	var obj *speechObject
	result, _, _ := createSpeechCOM.Call(uintptr(unsafe.Pointer(&clsid)), 0, 1, uintptr(unsafe.Pointer(&iid)), uintptr(unsafe.Pointer(&obj)))
	if int32(result) < 0 || obj == nil {
		return nil, fmt.Errorf("speech: create %s: HRESULT 0x%08x", class, uint32(result))
	}
	return obj, nil
}

//go:uintptrescapes
func (o *speechObject) invoke(method int, args ...uintptr) (uint32, error) {
	values := append([]uintptr{uintptr(unsafe.Pointer(o))}, args...)
	hr, _, _ := syscall.SyscallN(o.table[method], values...)
	runtime.KeepAlive(o)
	if int32(hr) < 0 {
		return uint32(hr), fmt.Errorf("speech: method %d: HRESULT 0x%08x", method, uint32(hr))
	}
	return uint32(hr), nil
}

func (o *speechObject) release() { _, _ = o.invoke(2) }

// preferSpeechVoice looks for an installed voice. Without a match, SAPI
// retains the user's default voice. Enumeration never installs a language.
func preferSpeechVoice(voice *speechObject, text string) {
	category, err := newSpeechObject("{A910187F-0C7A-45AC-92CC-59EDAFB77B53}", "{2D3D3845-39AF-4850-BBF9-40B49780011D}")
	if err != nil {
		return
	}
	defer category.release()
	location := windows.StringToUTF16Ptr("HKEY_LOCAL_MACHINE\\SOFTWARE\\Microsoft\\Speech\\Voices")
	// ISpObjectTokenCategory::SetId, with fCreateIfNotExist false.
	if _, err = category.invoke(15, uintptr(unsafe.Pointer(location)), 0); err != nil {
		return
	}
	languages := []string{"409", "809"}
	if strings.ContainsFunc(text, func(r rune) bool { return unicode.Is(unicode.Han, r) }) {
		languages = []string{"804", "404", "C04"}
	}
	for _, lang := range languages {
		filter := windows.StringToUTF16Ptr("Language=" + lang)
		var tokens, token *speechObject
		// EnumTokens, IEnumSpObjectTokens::Next, ISpVoice::SetVoice.
		if _, err := category.invoke(18, uintptr(unsafe.Pointer(filter)), 0, uintptr(unsafe.Pointer(&tokens))); err != nil || tokens == nil {
			continue
		}
		var count uint32
		_, err := tokens.invoke(3, 1, uintptr(unsafe.Pointer(&token)), uintptr(unsafe.Pointer(&count)))
		tokens.release()
		if err != nil || token == nil {
			continue
		}
		_, err = voice.invoke(18, uintptr(unsafe.Pointer(token)))
		token.release()
		if err == nil {
			return
		}
	}
}

// Speak reads plain text until the answer ends or ctx is cancelled.
func Speak(ctx context.Context, text string) error {
	return speakTo(ctx, text, nil)
}

// redirect is used only by tests to send speech into a private WAV stream
// without playing anything on the user's device.
func speakTo(ctx context.Context, text string, redirect func(*speechObject) (func(), error)) error {
	if ctx.Err() != nil || strings.TrimSpace(text) == "" {
		return ctx.Err()
	}
	words, err := windows.UTF16FromString(text)
	if err != nil {
		return err
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if err = windows.CoInitializeEx(0, windows.COINIT_MULTITHREADED); err != nil && !errors.Is(err, syscall.Errno(1)) {
		return err
	}
	defer windows.CoUninitialize()
	voice, err := newSpeechObject("{96749377-3391-11D2-9EE3-00C04F797396}", "{6C44DF74-72B9-4992-A1EC-EF996E0422D4}")
	if err != nil {
		return err
	}
	if redirect != nil {
		closeStream, err := redirect(voice)
		if err != nil {
			voice.release()
			return err
		}
		defer closeStream()
	}
	defer voice.release()
	preferSpeechVoice(voice, text)
	if ctx.Err() != nil {
		return ctx.Err()
	}
	// SPF_ASYNC | SPF_IS_NOT_XML. The answer cannot introduce markup,
	// file paths to play, or changes to the synthesis parameters.
	const async, purge, plain = 1, 2, 16
	if _, err := voice.invoke(20, uintptr(unsafe.Pointer(&words[0])), async|plain, 0); err != nil {
		return err
	}
	for {
		if ctx.Err() != nil {
			_, _ = voice.invoke(20, 0, async|purge|plain, 0)
			return ctx.Err()
		}
		// ISpVoice::WaitUntilDone returns S_FALSE for a wait that elapsed.
		hr, err := voice.invoke(32, 20)
		if err != nil || hr == 0 {
			return err
		}
	}
}
