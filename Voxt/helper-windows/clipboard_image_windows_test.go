//go:build windows

package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"image"
	"image/color"
	"image/draw"
	"image/jpeg"
	"image/png"
	"math/rand"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
)

func testDIB(img image.Image) []byte {
	bounds := img.Bounds()
	w, h := bounds.Dx(), bounds.Dy()
	header := make([]byte, 40)
	binary.LittleEndian.PutUint32(header[0:4], 40)
	binary.LittleEndian.PutUint32(header[4:8], uint32(w))
	binary.LittleEndian.PutUint32(header[8:12], uint32(h))
	binary.LittleEndian.PutUint16(header[12:14], 1)
	binary.LittleEndian.PutUint16(header[14:16], 32)
	pixels := make([]byte, w*h*4)
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			r, g, b, a := img.At(x, y).RGBA()
			i := (y*w + x) * 4
			pixels[i], pixels[i+1], pixels[i+2], pixels[i+3] = byte(b>>8), byte(g>>8), byte(r>>8), byte(a>>8)
		}
	}
	return append(header, pixels...)
}

func TestDecodeDIB(t *testing.T) {
	src := image.NewRGBA(image.Rect(0, 0, 4, 2))
	img, err := decodeDIB(testDIB(src))
	if err != nil {
		t.Fatal(err)
	}
	if img.Bounds().Dx() != 4 || img.Bounds().Dy() != 2 {
		t.Fatalf("bounds %v", img.Bounds())
	}
	if _, err := decodeDIB([]byte{1, 2, 3}); err == nil {
		t.Fatal("short DIB decoded")
	}
}

// A copied screen's DIB has the masks of its channels after the header.
func TestDecodeDIBWithMasks(t *testing.T) {
	src := image.NewRGBA(image.Rect(0, 0, 4, 2))
	draw.Draw(src, src.Rect, image.NewUniform(color.RGBA{R: 200, G: 100, B: 50}), image.Point{}, draw.Src) // the fourth byte is 0
	plain := testDIB(src)
	copy(plain[40:], bytes.Repeat([]byte{50, 100, 200, 0}, 8))
	masked := slices.Concat(plain[:40], []byte{0, 0, 0xff, 0, 0, 0xff, 0, 0, 0xff, 0, 0, 0}, plain[40:])
	binary.LittleEndian.PutUint32(masked[16:20], 3)
	for name, dib := range map[string][]byte{"plain": plain, "masks": masked} {
		img, err := decodeDIB(dib)
		if err != nil {
			t.Errorf("%s: %v", name, err)
			continue
		}
		if r, g, b, a := img.At(3, 1).RGBA(); r>>8 != 200 || g>>8 != 100 || b>>8 != 50 || a>>8 != 255 {
			t.Errorf("%s: %d %d %d %d", name, r>>8, g>>8, b>>8, a>>8)
		}
	}
}

// testDIBV5 is img as an app with transparency puts it on the clipboard.
func testDIBV5(img *image.NRGBA) []byte {
	b := img.Bounds()
	dib := make([]byte, 124)
	binary.LittleEndian.PutUint32(dib[0:], 124)
	binary.LittleEndian.PutUint32(dib[4:], uint32(b.Dx()))
	binary.LittleEndian.PutUint32(dib[8:], uint32(b.Dy()))
	binary.LittleEndian.PutUint16(dib[12:], 1)
	binary.LittleEndian.PutUint16(dib[14:], 32)
	binary.LittleEndian.PutUint32(dib[16:], 3)
	for i, mask := range []uint32{0xff0000, 0xff00, 0xff, 0xff000000} {
		binary.LittleEndian.PutUint32(dib[40+4*i:], mask)
	}
	for y := b.Dy() - 1; y >= 0; y-- {
		for x := range b.Dx() {
			c := img.NRGBAAt(x, y)
			dib = append(dib, c.B, c.G, c.R, c.A)
		}
	}
	return dib
}

// What an app copied keeps its colours and is white where it is transparent,
// whichever of the formats the app put there and Windows made of it.
func TestClipboardPicture(t *testing.T) {
	const pngFormat = 0xC123
	half := image.NewNRGBA(image.Rect(0, 0, 32, 32)) // red at the left, nothing at the right
	draw.Draw(half, image.Rect(0, 0, 16, 32), image.NewUniform(color.NRGBA{R: 255, A: 255}), image.Point{}, draw.Src)
	plain := testDIB(half) // what is transparent is black there
	unused := image.NewNRGBA(half.Rect)
	for i := range unused.Pix {
		if i%4 == 0 {
			unused.Pix[i] = 255 // red, the fourth byte 0
		}
	}
	red := image.NewNRGBA(half.Rect)
	draw.Draw(red, red.Rect, image.NewUniform(color.NRGBA{R: 255, A: 255}), image.Point{}, draw.Src)
	var file bytes.Buffer
	if err := png.Encode(&file, half); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name  string
		held  map[uintptr][]byte
		white bool // the right half, else red
	}{
		{"a PNG and the DIBs", map[uintptr][]byte{pngFormat: file.Bytes(), clipboardDIB: plain, clipboardDIBV5: testDIBV5(unused)}, true},
		{"a DIBV5 and the DIB made of it", map[uintptr][]byte{clipboardDIBV5: testDIBV5(half), clipboardDIB: plain}, true},
		{"a DIB and the DIBV5 made of it", map[uintptr][]byte{clipboardDIB: testDIB(red), clipboardDIBV5: testDIBV5(unused)}, false},
		{"a PNG that cannot be read", map[uintptr][]byte{pngFormat: []byte("no"), clipboardDIB: testDIB(red)}, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			img := clipboardPicture(pngFormat, func(format uintptr) []byte { return tc.held[format] })
			if img == nil {
				t.Fatal("no picture")
			}
			data, err := encodeJPEG(img, 0)
			if err != nil {
				t.Fatal(err)
			}
			sent, err := jpeg.Decode(bytes.NewReader(data))
			if err != nil {
				t.Fatal(err)
			}
			is := func(x int, white bool) bool {
				r, g, b, _ := sent.At(x, 16).RGBA()
				return r>>8 > 240 && (white && g>>8 > 240 && b>>8 > 240 || !white && g>>8 < 20 && b>>8 < 20)
			}
			if !is(4, false) || !is(28, tc.white) {
				t.Errorf("left %v, right %v", sent.At(4, 16), sent.At(28, 16))
			}
		})
	}
	if clipboardPicture(pngFormat, func(uintptr) []byte { return nil }) != nil {
		t.Error("a picture of nothing")
	}
}

func TestEncodeJPEGDownsizes(t *testing.T) {
	src := image.NewRGBA(image.Rect(0, 0, 3200, 1600))
	data, err := encodeJPEG(src, 1600)
	if err != nil {
		t.Fatal(err)
	}
	img, err := jpeg.Decode(bytes.NewReader(data))
	if err != nil {
		t.Fatal(err)
	}
	if img.Bounds().Dx() != 1600 || img.Bounds().Dy() != 800 {
		t.Fatalf("bounds %v", img.Bounds())
	}
	data, err = encodeJPEG(src, 0)
	if err != nil {
		t.Fatal(err)
	}
	img, _ = jpeg.Decode(bytes.NewReader(data))
	if img.Bounds().Dx() != 3200 {
		t.Fatalf("no-resize bounds %v", img.Bounds())
	}
}

// A picture whose JPEG would not fit in a line is sent smaller, not dropped.
func TestFitJPEGFitsInALine(t *testing.T) {
	noise := image.NewRGBA(image.Rect(0, 0, 3000, 2000))
	rand.New(rand.NewSource(1)).Read(noise.Pix)
	for i := 3; i < len(noise.Pix); i += 4 {
		noise.Pix[i] = 255
	}
	if whole, err := encodeJPEG(noise, 0); err != nil || len(whole) <= maxClipboardJPEG {
		t.Fatalf("%d bytes, %v: the test proves nothing", len(whole), err)
	}
	data, err := fitJPEG(noise, 1<<20, maxClipboardJPEG)
	if err != nil {
		t.Fatal(err)
	}
	line, err := json.Marshal(proto.ClipboardImageResult{JPEG: data})
	if err != nil || len(line) > proto.MaxLine-1024 {
		t.Errorf("a line of %d bytes, %v", len(line), err)
	}
	if cfg, err := jpeg.DecodeConfig(bytes.NewReader(data)); err != nil || cfg.Width <= proto.ScreenMaxSide {
		t.Errorf("%d wide, %v", cfg.Width, err)
	}
	if data, err = fitJPEG(image.NewRGBA(image.Rect(0, 0, 5000, 100)), 1<<20, maxClipboardJPEG); err != nil {
		t.Fatal(err)
	}
	if cfg, _ := jpeg.DecodeConfig(bytes.NewReader(data)); cfg.Width != 5000 {
		t.Errorf("one that fits is %d wide", cfg.Width)
	}
}

func TestDecodeImageFile(t *testing.T) {
	dir := t.TempDir()
	pngPath := filepath.Join(dir, "pic.png")
	f, _ := os.Create(pngPath)
	png.Encode(f, image.NewRGBA(image.Rect(0, 0, 2, 2)))
	f.Close()
	if img := decodeImageFile(pngPath); img == nil {
		t.Error("a PNG file was not read")
	}
	txtPath := filepath.Join(dir, "notes.txt")
	os.WriteFile(txtPath, []byte("hi"), 0o644)
	if img := decodeImageFile(txtPath); img != nil {
		t.Error("a text file decoded as an image")
	}
}
