//go:build !darwin

package lang

func convertChineseScript(string, string) (string, bool) {
	return "", false
}

func MandarinPinyin(string) string {
	return ""
}

func ChineseWord(string, int, int) (int, int, bool) {
	return 0, 0, false
}
