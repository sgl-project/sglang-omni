package macx

import (
	"errors"
	"runtime"
	"strings"
	"sync"
	"unsafe"

	"github.com/ebitengine/purego"
	"github.com/ebitengine/purego/objc"
)

var loadVision = sync.OnceValue(func() error {
	if err := load(); err != nil {
		return err
	}
	_, err := purego.Dlopen("/System/Library/Frameworks/Vision.framework/Vision", purego.RTLD_GLOBAL|purego.RTLD_NOW)
	return err
})

// ImageText runs Vision on an in-memory image without sending it to a model.
func ImageText(data []byte) (string, error) {
	if err := loadVision(); err != nil {
		return "", err
	}
	var lines []string
	if len(data) > 0 {
		pooled(func() {
			sel := objc.RegisterName
			blob := class("NSData").Send(sel("dataWithBytes:length:"), uintptr(unsafe.Pointer(&data[0])), uintptr(len(data)))
			runtime.KeepAlive(data)
			opts := class("NSDictionary").Send(sel("dictionary"))
			handler := class("VNImageRequestHandler").Send(pdfSelAlloc).Send(sel("initWithData:options:"), blob, opts)
			if handler == 0 {
				return
			}
			defer handler.Send(pdfSelRelease)
			request := class("VNRecognizeTextRequest").Send(sel("new"))
			if request == 0 {
				return
			}
			defer request.Send(pdfSelRelease)
			if request.Send(sel("respondsToSelector:"), sel("setAutomaticallyDetectsLanguage:")) != 0 {
				request.Send(sel("setAutomaticallyDetectsLanguage:"), uintptr(1))
			}
			requests := class("NSArray").Send(sel("arrayWithObject:"), request)
			if !objc.Send[bool](handler, sel("performRequests:error:"), requests, uintptr(0)) {
				return
			}
			results := request.Send(sel("results"))
			for i, n := 0, objc.Send[int](results, sel("count")); i < n; i++ {
				obs := results.Send(sel("objectAtIndex:"), uintptr(i))
				best := obs.Send(sel("topCandidates:"), uintptr(1)).Send(sel("firstObject"))
				if best != 0 {
					lines = append(lines, goString(best.Send(pdfSelString)))
				}
			}
		})
	}
	if len(lines) == 0 {
		return "", errors.New("macx: no text recognized")
	}
	return strings.Join(lines, "\n"), nil
}
