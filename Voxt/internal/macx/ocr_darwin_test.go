package macx

import (
	"bytes"
	"image"
	"image/color"
	"image/png"
	"strings"
	"testing"

	"golang.org/x/image/draw"
	"golang.org/x/image/font"
	"golang.org/x/image/font/basicfont"
	"golang.org/x/image/math/fixed"
)

func TestImageText(t *testing.T) {
	small := image.NewGray(image.Rect(0, 0, 210, 40))
	draw.Draw(small, small.Bounds(), image.NewUniform(color.White), image.Point{}, draw.Src)
	d := font.Drawer{Dst: small, Src: image.Black, Face: basicfont.Face7x13, Dot: fixed.P(14, 24)}
	d.DrawString("MEETING REPORT 2026")
	large := image.NewGray(image.Rect(0, 0, 1050, 200))
	draw.CatmullRom.Scale(large, large.Bounds(), small, small.Bounds(), draw.Src, nil)
	var buf bytes.Buffer
	if err := png.Encode(&buf, large); err != nil {
		t.Fatal(err)
	}
	got, err := ImageText(buf.Bytes())
	if err != nil || !strings.Contains(got, "2026") {
		t.Fatalf("image text %q: %v", got, err)
	}
}
