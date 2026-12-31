//go:build darwin

package macx

import (
	"errors"
	"runtime"
	"sync"
	"unsafe"

	"github.com/ebitengine/purego"
	"github.com/ebitengine/purego/objc"
)

var imageIO struct {
	once sync.Once
	err  error

	sourceWithData      func(data, options objc.ID) uintptr
	white               func(name uintptr) uintptr
	thumbnail           func(source uintptr, index int, options objc.ID) uintptr
	destinationWithData func(data, kind objc.ID, count int, options objc.ID) uintptr
	addImage            func(destination, image uintptr, properties objc.ID)
	finalize            func(destination uintptr) bool
	release             func(uintptr)

	fromImageAlways uintptr
	background      uintptr
	whiteName       uintptr
	withTransform   uintptr
	quality         uintptr
}

var (
	selDictionary  = objc.RegisterName("dictionary")
	selSetObject   = objc.RegisterName("setObject:forKey:")
	selNumberBool  = objc.RegisterName("numberWithBool:")
	selNumberFloat = objc.RegisterName("numberWithDouble:")
	selData        = objc.RegisterName("data")
	selDataBytes   = objc.RegisterName("dataWithBytes:length:")
	selPasteboard  = objc.RegisterName("generalPasteboard")
	selDataForType = objc.RegisterName("dataForType:")
)

func loadImageIO() error {
	if err := load(); err != nil {
		return err
	}
	imageIO.once.Do(func() {
		const rtld = purego.RTLD_GLOBAL | purego.RTLD_NOW
		lib, err := purego.Dlopen("/System/Library/Frameworks/ImageIO.framework/ImageIO", rtld)
		if err != nil {
			imageIO.err = err
			return
		}
		foundation, err := purego.Dlopen("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation", rtld)
		if err != nil {
			imageIO.err = err
			return
		}
		graphics, err := purego.Dlopen("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics", rtld)
		if err != nil {
			imageIO.err = err
			return
		}
		purego.RegisterLibFunc(&imageIO.sourceWithData, lib, "CGImageSourceCreateWithData")
		purego.RegisterLibFunc(&imageIO.white, graphics, "CGColorGetConstantColor")
		purego.RegisterLibFunc(&imageIO.thumbnail, lib, "CGImageSourceCreateThumbnailAtIndex")
		purego.RegisterLibFunc(&imageIO.destinationWithData, lib, "CGImageDestinationCreateWithData")
		purego.RegisterLibFunc(&imageIO.addImage, lib, "CGImageDestinationAddImage")
		purego.RegisterLibFunc(&imageIO.finalize, lib, "CGImageDestinationFinalize")
		purego.RegisterLibFunc(&imageIO.release, foundation, "CFRelease")
		for name, target := range map[string]*uintptr{
			"kCGImageSourceCreateThumbnailFromImageAlways": &imageIO.fromImageAlways,
			"kCGImageSourceCreateThumbnailWithTransform":   &imageIO.withTransform,
			"kCGImageDestinationLossyCompressionQuality":   &imageIO.quality,
			"kCGImageDestinationBackgroundColor":           &imageIO.background,
		} {
			if *target, err = axConstant(lib, name); err != nil {
				imageIO.err = err
				return
			}
		}
		imageIO.whiteName, imageIO.err = axConstant(graphics, "kCGColorWhite")
	})
	return imageIO.err
}

// nsDictionary holds values by CFString keys; the pool frees it.
func nsDictionary(values map[uintptr]objc.ID) objc.ID {
	dictionary := class("NSMutableDictionary").Send(selDictionary)
	for key, value := range values {
		dictionary.Send(selSetObject, value, key)
	}
	return dictionary
}

// nsData copies data into an NSData; the pool frees it.
func nsData(data []byte) objc.ID {
	copied := class("NSData").Send(selDataBytes, unsafe.Pointer(unsafe.SliceData(data)), len(data))
	runtime.KeepAlive(data)
	return copied
}

// PasteboardPicture is the picture on the general pasteboard as it was copied,
// of any size; nil without one. Main thread.
func PasteboardPicture() (picture []byte) {
	if load() != nil {
		return nil
	}
	pooled(func() { picture = pictureOn(class("NSPasteboard").Send(selPasteboard)) })
	return picture
}

func pictureOn(pasteboard objc.ID) []byte {
	for _, kind := range []string{"public.png", "public.jpeg", "public.heic", "public.tiff", "org.webmproject.webp"} {
		if picture := pdfBytes(pasteboard.Send(selDataForType, pdfNSString(kind))); len(picture) > 0 {
			return picture
		}
	}
	return nil
}

// PictureJPEG converts a picture of any format macOS reads (HEIC) to an
// upright JPEG as large as it was, on white, its quality 0 to 1.
func PictureJPEG(picture []byte, quality float64) (jpeg []byte, err error) {
	if err := loadImageIO(); err != nil {
		return nil, err
	}
	pooled(func() {
		number := class("NSNumber")
		source := imageIO.sourceWithData(nsData(picture), 0)
		if source == 0 {
			err = errors.New("macx: cannot open the picture")
			return
		}
		defer imageIO.release(source)
		// The one call that turns it upright; without a size it is not made smaller.
		image := imageIO.thumbnail(source, 0, nsDictionary(map[uintptr]objc.ID{
			imageIO.fromImageAlways: number.Send(selNumberBool, true),
			imageIO.withTransform:   number.Send(selNumberBool, true),
		}))
		if image == 0 {
			err = errors.New("macx: cannot read the picture")
			return
		}
		defer imageIO.release(image)
		data := class("NSMutableData").Send(selData)
		destination := imageIO.destinationWithData(data, pdfNSString("public.jpeg"), 1, 0)
		if destination == 0 {
			err = errors.New("macx: no JPEG encoder")
			return
		}
		defer imageIO.release(destination)
		imageIO.addImage(destination, image, nsDictionary(map[uintptr]objc.ID{
			imageIO.quality:    number.Send(selNumberFloat, quality),
			imageIO.background: objc.ID(imageIO.white(imageIO.whiteName)),
		}))
		if !imageIO.finalize(destination) {
			err = errors.New("macx: cannot convert the picture")
			return
		}
		jpeg = pdfBytes(data)
	})
	return jpeg, err
}
