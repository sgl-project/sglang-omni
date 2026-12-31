//go:build darwin

package macx

import (
	"bytes"
	"image"
	"image/color"
	"image/draw"
	"image/jpeg"
	"image/png"
	"testing"

	"github.com/ebitengine/purego"
	"github.com/ebitengine/purego/objc"
)

// writeHEIC is a HEIC picture 800 by 400, red at its left and blue at its
// right, as a phone held upright does: on its side, with orientation 6.
func writeHEIC(t *testing.T) []byte {
	t.Helper()
	if err := loadImageIO(); err != nil {
		t.Fatal(err)
	}
	picture := image.NewRGBA(image.Rect(0, 0, 800, 400))
	draw.Draw(picture, picture.Rect, image.NewUniform(color.RGBA{B: 255, A: 255}), image.Point{}, draw.Src)
	draw.Draw(picture, image.Rect(0, 0, 400, 400), image.NewUniform(color.RGBA{R: 255, A: 255}), image.Point{}, draw.Src)
	var encoded bytes.Buffer
	if err := png.Encode(&encoded, picture); err != nil {
		t.Fatal(err)
	}
	lib, err := purego.Dlopen("/System/Library/Frameworks/ImageIO.framework/ImageIO", purego.RTLD_GLOBAL|purego.RTLD_NOW)
	if err != nil {
		t.Fatal(err)
	}
	orientation, err := axConstant(lib, "kCGImagePropertyOrientation")
	if err != nil {
		t.Fatal(err)
	}
	var addFromSource func(destination, source uintptr, index int, properties objc.ID)
	purego.RegisterLibFunc(&addFromSource, lib, "CGImageDestinationAddImageFromSource")
	var heic []byte
	pooled(func() {
		source := imageIO.sourceWithData(nsData(encoded.Bytes()), 0)
		if source == 0 {
			return
		}
		defer imageIO.release(source)
		data := class("NSMutableData").Send(selData)
		destination := imageIO.destinationWithData(data, pdfNSString("public.heic"), 1, 0)
		if destination == 0 {
			return
		}
		defer imageIO.release(destination)
		addFromSource(destination, source, 0, nsDictionary(map[uintptr]objc.ID{orientation: class("NSNumber").Send(objc.RegisterName("numberWithInteger:"), 6)}))
		if imageIO.finalize(destination) {
			heic = pdfBytes(data)
		}
	})
	if len(heic) == 0 {
		t.Skip("this Mac has no HEIC encoder")
	}
	return heic
}

func TestPictureJPEGReadsHEICUpright(t *testing.T) {
	data, err := PictureJPEG(writeHEIC(t), .7)
	if err != nil {
		t.Fatal(err)
	}
	picture, err := jpeg.Decode(bytes.NewReader(data))
	if err != nil {
		t.Fatal(err)
	}
	if got := picture.Bounds().Size(); got != image.Pt(400, 800) {
		t.Fatalf("%v, want the whole picture upright", got)
	}
	top := color.RGBAModel.Convert(picture.At(200, 100)).(color.RGBA)
	foot := color.RGBAModel.Convert(picture.At(200, 700)).(color.RGBA)
	if top.R < 150 || top.B > 100 || foot.B < 150 || foot.R > 100 {
		t.Errorf("the top is %v and the foot %v, want red over blue", top, foot)
	}
}

// What is transparent becomes white, not black.
func TestPictureJPEGIsOnWhite(t *testing.T) {
	var clear bytes.Buffer
	if err := png.Encode(&clear, image.NewNRGBA(image.Rect(0, 0, 40, 40))); err != nil {
		t.Fatal(err)
	}
	data, err := PictureJPEG(clear.Bytes(), .7)
	if err != nil {
		t.Fatal(err)
	}
	picture, err := jpeg.Decode(bytes.NewReader(data))
	if err != nil {
		t.Fatal(err)
	}
	if r, _, _, _ := picture.At(20, 20).RGBA(); r < 0xf000 {
		t.Errorf("the ground is %v", picture.At(20, 20))
	}
}

// A copied picture comes back as it was. Not on the user's own pasteboard.
func TestPasteboardPicture(t *testing.T) {
	if err := load(); err != nil {
		t.Fatal(err)
	}
	var copied bytes.Buffer
	if err := png.Encode(&copied, image.NewNRGBA(image.Rect(0, 0, 40, 30))); err != nil {
		t.Fatal(err)
	}
	var got []byte
	pooled(func() {
		pasteboard := class("NSPasteboard").Send(objc.RegisterName("pasteboardWithUniqueName"))
		pasteboard.Send(objc.RegisterName("clearContents"))
		pasteboard.Send(objc.RegisterName("setData:forType:"), nsData(copied.Bytes()), pdfNSString("public.png"))
		got = pictureOn(pasteboard)
		pasteboard.Send(objc.RegisterName("releaseGlobally"))
	})
	if !bytes.Equal(got, copied.Bytes()) {
		t.Errorf("%d bytes, want %d", len(got), copied.Len())
	}
}

func TestPictureJPEGReportsJunk(t *testing.T) {
	for _, junk := range [][]byte{nil, []byte("not a picture")} {
		if data, err := PictureJPEG(junk, .7); err == nil || data != nil {
			t.Errorf("%q: %d bytes, %v", junk, len(data), err)
		}
	}
}
