package imgconv

import (
	"bytes"
	"encoding/base64"
	"image"
	"image/color"
	"image/draw"
	"image/gif"
	"image/jpeg"
	"image/png"
	"testing"

	"golang.org/x/image/bmp"
	"golang.org/x/image/tiff"
)

var red, blue = color.RGBA{R: 255, A: 255}, color.RGBA{B: 255, A: 255}

// halves is a picture red at its left and blue at its right.
func halves(w, h int) *image.RGBA {
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	draw.Draw(img, img.Rect, image.NewUniform(blue), image.Point{}, draw.Src)
	draw.Draw(img, image.Rect(0, 0, w/2, h), image.NewUniform(red), image.Point{}, draw.Src)
	return img
}

func encoded(t *testing.T, format string, img image.Image) []byte {
	t.Helper()
	var out bytes.Buffer
	var err error
	switch format {
	case "png":
		err = png.Encode(&out, img)
	case "jpeg":
		err = jpeg.Encode(&out, img, nil)
	case "gif":
		err = gif.Encode(&out, img, nil)
	case "bmp":
		err = bmp.Encode(&out, img)
	case "tiff":
		err = tiff.Encode(&out, img, nil)
	}
	if err != nil {
		t.Fatal(err)
	}
	return out.Bytes()
}

// near says whether img is c at x, y.
func near(img image.Image, x, y int, c color.RGBA) bool {
	got := color.RGBAModel.Convert(img.At(img.Bounds().Min.X+x, img.Bounds().Min.Y+y)).(color.RGBA)
	off := func(a, b uint8) bool { return max(a, b)-min(a, b) > 60 }
	return !off(got.R, c.R) && !off(got.G, c.G) && !off(got.B, c.B) && got.A == 255
}

// What the APIs take goes as it is, at any size; the rest becomes a JPEG as
// large as it was. Only the thumbnail is small.
func TestReadKeepsWhatTheAPITakes(t *testing.T) {
	webp, err := base64.StdEncoding.DecodeString("UklGRiQAAABXRUJQVlA4IBgAAAAwAQCdASoBAAEAAwA0JaQAA3AA/vuUAAA=")
	if err != nil {
		t.Fatal(err)
	}
	long := halves(1170, 9000)
	for _, tc := range []struct {
		name string
		data []byte
		w, h int
		kept bool
	}{
		{"long png", encoded(t, "png", long), 1170, 9000, true},
		{"large jpeg", encoded(t, "jpeg", halves(4032, 3024)), 4032, 3024, true},
		{"gif", encoded(t, "gif", halves(1800, 40)), 1800, 40, false},
		{"webp", webp, 1, 1, false},
		{"bmp", encoded(t, "bmp", halves(2000, 100)), 2000, 100, false},
		{"tiff", encoded(t, "tiff", halves(2000, 100)), 2000, 100, false},
	} {
		p, err := Read(tc.data)
		if err != nil {
			t.Errorf("%s: %v", tc.name, err)
			continue
		}
		cfg, format, err := image.DecodeConfig(bytes.NewReader(p.Data))
		if err != nil || cfg.Width != tc.w || cfg.Height != tc.h || p.Width != tc.w || p.Height != tc.h {
			t.Errorf("%s: sent %d by %d (%v), says %d by %d", tc.name, cfg.Width, cfg.Height, err, p.Width, p.Height)
		}
		if bytes.Equal(p.Data, tc.data) != tc.kept || !tc.kept && format != "jpeg" {
			t.Errorf("%s: sent as another %s", tc.name, format)
		}
		if s := p.Thumb.Bounds().Size(); max(s.X, s.Y) > ThumbSide || tc.w > ThumbSide && s.X != ThumbSide && s.Y != ThumbSide {
			t.Errorf("%s: the thumbnail is %v", tc.name, s)
		}
		if tc.name != "webp" && (!near(p.Thumb, 3, 1, red) || !near(p.Thumb, p.Thumb.Bounds().Dx()-4, 1, blue)) {
			t.Errorf("%s: the thumbnail shows another picture", tc.name)
		}
	}
	if _, err := Read([]byte("not a picture")); err == nil {
		t.Error("junk was read")
	}
	if data := encoded(t, "png", halves(90, 60)); true {
		if _, err := Read(data[:len(data)/2]); err == nil {
			t.Error("half a file was read")
		}
	}
}

// oriented marks a JPEG as a camera does, to be turned by orientation o.
func oriented(jpg []byte, o byte) []byte {
	exif := append([]byte{0xff, 0xe1, 0, 34}, "Exif\x00\x00MM\x00*\x00\x00\x00\x08\x00\x01\x01\x12\x00\x03\x00\x00\x00\x01\x00"...)
	exif = append(exif, o, 0, 0, 0, 0, 0, 0)
	return bytes.Join([][]byte{jpg[:2], exif, jpg[2:]}, nil)
}

// A photo its camera marked is sent, shown and measured upright.
func TestReadTurnsPhotosUpright(t *testing.T) {
	plain := encoded(t, "jpeg", halves(1600, 800))
	for o, want := range map[byte]struct {
		w, h     int
		redAt    image.Point
		blueAt   image.Point
		sameData bool
	}{
		1: {1600, 800, image.Pt(100, 100), image.Pt(1500, 700), true},
		3: {1600, 800, image.Pt(1500, 700), image.Pt(100, 100), false},
		6: {800, 1600, image.Pt(100, 100), image.Pt(100, 1500), false},
		8: {800, 1600, image.Pt(100, 1500), image.Pt(100, 100), false},
	} {
		data := oriented(plain, o)
		p, err := Read(data)
		if err != nil {
			t.Fatal(o, err)
		}
		whole, err := Whole(p.Data)
		if err != nil {
			t.Fatal(o, err)
		}
		if whole.Bounds().Size() != image.Pt(want.w, want.h) || p.Width != want.w || p.Height != want.h || !near(whole, want.redAt.X, want.redAt.Y, red) || !near(whole, want.blueAt.X, want.blueAt.Y, blue) {
			t.Errorf("orientation %d: %v, says %d by %d", o, whole.Bounds(), p.Width, p.Height)
		}
		if bytes.Equal(p.Data, data) != want.sameData || orientation(p.Data) > 1 {
			t.Errorf("orientation %d: kept %v, still marked %d", o, bytes.Equal(p.Data, data), orientation(p.Data))
		}
	}
}

// What is transparent shows white, never black: dark ink stays readable.
func TestTransparencyIsWhite(t *testing.T) {
	ink := image.NewNRGBA(image.Rect(0, 0, 1200, 60))
	draw.Draw(ink, image.Rect(0, 0, 600, 60), image.NewUniform(color.Black), image.Point{}, draw.Src)
	white, black := color.RGBA{255, 255, 255, 255}, color.RGBA{A: 255}
	for _, format := range []string{"png", "tiff"} {
		p, err := Read(encoded(t, format, ink))
		if err != nil {
			t.Fatal(err)
		}
		whole, err := Whole(p.Data)
		if err != nil {
			t.Fatal(err)
		}
		for name, img := range map[string]image.Image{"thumbnail": p.Thumb, "whole": whole} {
			if w := img.Bounds().Dx(); !near(img, 5, 5, black) || !near(img, w-6, 5, white) {
				t.Errorf("%s %s: the ground is not white", format, name)
			}
		}
	}
}

// Only an empty page is blank, not one with a line on it.
func TestBlank(t *testing.T) {
	page := image.NewRGBA(image.Rect(0, 0, 400, 500))
	draw.Draw(page, page.Rect, image.White, image.Point{}, draw.Src)
	if !Blank(encoded(t, "jpeg", page)) {
		t.Error("an empty page is not blank")
	}
	draw.Draw(page, image.Rect(100, 200, 160, 203), image.NewUniform(color.Gray{Y: 90}), image.Point{}, draw.Src)
	if Blank(encoded(t, "jpeg", page)) || Blank([]byte("junk")) {
		t.Error("a page with a line is blank")
	}
}

// A picture longer than the graphics card draws is previewed smaller.
func TestWholeCanBeDrawn(t *testing.T) {
	for _, h := range []int{textureSide, 20000} {
		img, err := Whole(encoded(t, "png", halves(100, h)))
		if err != nil {
			t.Fatal(err)
		}
		if b := img.Bounds(); b.Dy() != textureSide || b.Dx() != 100*textureSide/h {
			t.Errorf("%d high: %v", h, b)
		}
	}
}
