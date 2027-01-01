// Package imgconv reads a picture the user added: what a language model
// request carries, and what the app shows of it.
package imgconv

import (
	"bytes"
	"encoding/binary"
	"image"
	"image/color"
	"image/jpeg"
	"slices"

	_ "image/gif" // decode only
	_ "image/png" // decode only

	_ "golang.org/x/image/bmp" // decode only
	"golang.org/x/image/draw"
	_ "golang.org/x/image/tiff" // decode only
	_ "golang.org/x/image/webp" // decode only
)

// Quality is a converted picture's as a JPEG, 0 to 1, as the helper's.
const Quality = .7

// ThumbSide is a thumbnail's longest side: sharp at every card size and
// scale, and at most 4 MB in memory where a photo takes 50.
const ThumbSide = 1024

// Picture is a picture the user added.
type Picture struct {
	Data          []byte      // what the model gets: JPEG or PNG
	Thumb         image.Image // on white, its longest side at most ThumbSide
	Width, Height int         // Data's
}

// sent are the formats every built-in service takes: Gemini and xAI take no
// GIF, OpenAI none that moves, and Zhipu no WebP either.
var sent = []string{"jpeg", "png"}

// Read reads picture data of any format image.Decode knows, a GIF's first
// frame. What the APIs take stays as it is, unless a camera marked it to be
// turned; the rest becomes a JPEG as large as it was.
func Read(data []byte) (Picture, error) {
	img, format, err := image.Decode(bytes.NewReader(data))
	if err != nil {
		return Picture{}, err
	}
	turn := orientation(data)
	img = OnWhite(orient(img, turn))
	if turn > 1 || !slices.Contains(sent, format) {
		var out bytes.Buffer
		if err := jpeg.Encode(&out, img, &jpeg.Options{Quality: Quality * 100}); err != nil {
			return Picture{}, err
		}
		data = out.Bytes()
	}
	b := img.Bounds()
	return Picture{Data: data, Thumb: within(img, ThumbSide), Width: b.Dx(), Height: b.Dy()}, nil
}

// within is img with its longest side at most side.
func within(img image.Image, side int) image.Image {
	b := img.Bounds()
	long := max(b.Dx(), b.Dy())
	if long <= side {
		return img
	}
	small := image.NewRGBA(image.Rect(0, 0, max(b.Dx()*side/long, 1), max(b.Dy()*side/long, 1)))
	draw.ApproxBiLinear.Scale(small, small.Rect, img, b, draw.Src, nil)
	return small
}

// textureSide is the longest side Direct3D 11 and Metal draw: a longer
// picture shows nothing.
const textureSide = 16384

// Whole is the whole of a Picture's Data, on white, as large as it can be
// drawn.
func Whole(data []byte) (image.Image, error) {
	img, _, err := image.Decode(bytes.NewReader(data))
	if err != nil {
		return nil, err
	}
	return within(OnWhite(img), textureSide), nil
}

// OnWhite is img without transparency, which a JPEG shows as black.
func OnWhite(img image.Image) image.Image {
	if o, ok := img.(interface{ Opaque() bool }); ok && o.Opaque() {
		return img
	}
	out := image.NewRGBA(img.Bounds())
	draw.Draw(out, out.Rect, image.White, image.Point{}, draw.Src)
	draw.Draw(out, out.Rect, img, out.Rect.Min, draw.Over)
	return out
}

// Blank says whether a picture is white all over, as an empty page.
func Blank(data []byte) bool {
	img, _, err := image.Decode(bytes.NewReader(data))
	if err != nil {
		return false
	}
	b := img.Bounds()
	for y := b.Min.Y; y < b.Max.Y; y++ {
		for x := b.Min.X; x < b.Max.X; x++ {
			if color.GrayModel.Convert(img.At(x, y)).(color.Gray).Y < 230 {
				return false
			}
		}
	}
	return true
}

// orientation is a JPEG's EXIF orientation, 1 to 8, or 0 without one.
func orientation(jpg []byte) int {
	if !bytes.HasPrefix(jpg, []byte{0xff, 0xd8}) {
		return 0
	}
	for i := 2; i+4 <= len(jpg) && jpg[i] == 0xff; {
		marker, size := jpg[i+1], int(binary.BigEndian.Uint16(jpg[i+2:]))
		if marker == 0xda || size < 2 || i+2+size > len(jpg) { // the image data starts
			return 0
		}
		if segment := jpg[i+4 : i+2+size]; marker == 0xe1 && len(segment) > 14 && string(segment[:6]) == "Exif\x00\x00" {
			return tiffOrientation(segment[6:])
		}
		i += 2 + size
	}
	return 0
}

// tiffOrientation reads the Orientation tag of the first IFD of TIFF data.
func tiffOrientation(t []byte) int {
	order := binary.ByteOrder(binary.BigEndian)
	if string(t[:2]) == "II" {
		order = binary.LittleEndian
	}
	ifd := int(order.Uint32(t[4:]))
	if ifd < 8 || ifd+2 > len(t) {
		return 0
	}
	for e, n := ifd+2, int(order.Uint16(t[ifd:])); e+12 <= len(t) && n > 0; e, n = e+12, n-1 {
		if order.Uint16(t[e:]) == 0x0112 {
			if o := int(order.Uint16(t[e+8:])); o <= 8 {
				return o
			}
			return 0
		}
	}
	return 0
}

// orient turns and flips img as EXIF orientation o says it is to show.
func orient(img image.Image, o int) image.Image {
	if o <= 1 {
		return img
	}
	b := img.Bounds()
	w, h := b.Dx(), b.Dy()
	from := image.NewRGBA(image.Rect(0, 0, w, h))
	draw.Draw(from, from.Rect, img, b.Min, draw.Src)
	size := image.Rect(0, 0, w, h)
	if o >= 5 {
		size = image.Rect(0, 0, h, w)
	}
	out := image.NewRGBA(size)
	for y := range size.Dy() {
		for x := range size.Dx() {
			sx, sy := x, y
			if o >= 5 {
				sx, sy = y, x
			}
			if o == 2 || o == 3 || o == 7 || o == 8 {
				sx = w - 1 - sx
			}
			if o == 3 || o == 4 || o == 6 || o == 7 {
				sy = h - 1 - sy
			}
			copy(out.Pix[out.PixOffset(x, y):], from.Pix[from.PixOffset(sx, sy):][:4])
		}
	}
	return out
}
