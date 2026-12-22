//go:build !darwin

package macx

import "errors"

func ImageText([]byte) (string, error) { return "", errors.New("macx: image text requires macOS") }
