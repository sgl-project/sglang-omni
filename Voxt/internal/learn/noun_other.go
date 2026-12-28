//go:build !darwin

package learn

func nounCorrection(_, _ []rune, _, _, _, _ int, _ bool) (string, string) {
	return "", ""
}
