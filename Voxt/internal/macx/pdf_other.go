//go:build !darwin

package macx

import (
	"context"
	"errors"
)

// ReadsPDF says that ReadPDF works on this system.
const ReadsPDF = false

// ReadPDF reports that native PDF extraction needs PDFKit on macOS.
func ReadPDF(context.Context, string) (string, [][]byte, int, error) {
	return "", nil, 0, errors.New("macx: PDF input requires macOS")
}
