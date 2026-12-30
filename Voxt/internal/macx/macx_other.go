//go:build !darwin

package macx

func frontmost() App { return App{} }

func mouseButtonDown() bool { return false }

func systemProxies() Proxies { return Proxies{} }

func windowNumber(uintptr) int { return 0 }

func windowAt(int, int) int { return 0 }

func windowServerFrame(uintptr) (WindowFrame, bool) { return WindowFrame{}, false }

func accessibilityFocusedWindowFrame(int) (WindowFrame, bool) { return WindowFrame{}, false }

func windowServerFocusedWindowFrame(int) (WindowFrame, bool) { return WindowFrame{}, false }

func LargestWindowFrame(int) (WindowFrame, bool) { return WindowFrame{}, false }
