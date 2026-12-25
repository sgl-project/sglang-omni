//go:build !darwin

package macx

import "time"

func activate(int, time.Duration, func(func())) (bool, time.Duration) { return false, 0 }

func frontmost() App { return App{} }

func mouseButtonDown() bool { return false }

func commandDown() bool { return false }

func alignmentTick() {}

func textFrame(int, int, string) (WindowFrame, bool) { return WindowFrame{}, false }

func systemProxies() Proxies { return Proxies{} }

func windowNumber(uintptr) int { return 0 }

func windowAt(int, int) int { return 0 }

func windowServerFrame(uintptr) (WindowFrame, bool) { return WindowFrame{}, false }

func accessibilityFocusedWindowFrame(int) (WindowFrame, bool) { return WindowFrame{}, false }

func windowServerFocusedWindowFrame(int) (WindowFrame, bool) { return WindowFrame{}, false }
