//go:build darwin

package macx

import (
	"bytes"
	"context"
	"errors"
	"image/color"
	"image/jpeg"
	"strings"
	"testing"
)

func TestReadPDFWithMixedTextAndScanRendersOnlyScannedPage(t *testing.T) {
	text, pages, pageCount, err := ReadPDF(t.Context(), "../../testdata/rewrite-box/mixed-text-scan.pdf")
	if err != nil {
		t.Fatal(err)
	}
	if pageCount != 2 || !strings.Contains(text, "real text") {
		t.Fatalf("mixed PDF text: pageCount %d, text %q", pageCount, text)
	}
	if len(pages) != 1 {
		t.Fatalf("mixed PDF returned %d page images, want only the scanned page", len(pages))
	}
}

func TestReadPDFWithThinTextLayerRendersPages(t *testing.T) {
	text, pages, pageCount, err := ReadPDF(t.Context(), "../../testdata/rewrite-box/thin-text.pdf")
	if err != nil {
		t.Fatal(err)
	}
	if pageCount != 2 || !strings.Contains(text, "1") || !strings.Contains(text, "2") {
		t.Fatalf("thin text layer was lost: pageCount %d, text %q", pageCount, text)
	}
	if len(pages) != 2 {
		t.Fatalf("a scanned PDF with only page numbers returned %d page images, want 2", len(pages))
	}
}

func TestReadPDF(t *testing.T) {
	text, pages, pageCount, err := ReadPDF(t.Context(), "../../testdata/rewrite-box/text.pdf")
	if err != nil {
		t.Fatal(err)
	}
	if pageCount != 2 || len(pages) != 0 || !strings.Contains(text, "First line") || !strings.Contains(text, "Sixth line") {
		t.Fatalf("text PDF: pageCount %d, %d rendered pages, text %q", pageCount, len(pages), text)
	}

	text, pages, pageCount, err = ReadPDF(t.Context(), "../../testdata/rewrite-box/scanned.pdf")
	if err != nil {
		t.Fatal(err)
	}
	if text != "" || pageCount != 6 || len(pages) != 6 {
		t.Fatalf("scanned PDF: text %q, pageCount %d, %d rendered pages", text, pageCount, len(pages))
	}
	var previous color.RGBA
	for index, page := range pages {
		image, err := jpeg.Decode(bytes.NewReader(page))
		if err != nil {
			t.Fatalf("page %d is not a JPEG: %v", index+1, err)
		}
		bounds := image.Bounds()
		if bounds.Dx() == 0 || bounds.Dy() == 0 || bounds.Dx() > 1600 || bounds.Dy() > 1600 {
			t.Fatalf("page %d dimensions %dx%d", index+1, bounds.Dx(), bounds.Dy())
		}
		center := color.RGBAModel.Convert(image.At(bounds.Dx()/2, bounds.Dy()/2)).(color.RGBA)
		if center.A != 255 {
			t.Fatalf("page %d is blank: %+v", index+1, center)
		}
		if index > 0 && (center.R <= previous.R || center.G <= previous.G || center.B <= previous.B) {
			t.Fatalf("pages are out of order: page %d is %+v after %+v", index+1, center, previous)
		}
		previous = center
	}
}

// A PDF that opens with a password only says so, and one whose reading was
// cancelled gives nothing.
func TestReadPDFLockedAndCancelled(t *testing.T) {
	if _, pages, _, err := ReadPDF(t.Context(), "../../testdata/rewrite-box/locked.pdf"); !errors.Is(err, ErrPDFLocked) || pages != nil {
		t.Errorf("locked: %d pages, %v", len(pages), err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, pages, _, err := ReadPDF(ctx, "../../testdata/rewrite-box/scanned.pdf"); !errors.Is(err, context.Canceled) || pages != nil {
		t.Errorf("cancelled: %d pages, %v", len(pages), err)
	}
}
