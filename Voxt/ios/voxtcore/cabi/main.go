// Command cabi is voxtcore's C ABI, built as a static library
// (-buildmode=c-archive, scripts/build-core.sh) that the iOS app links.
// Its functions are declared in VoxtKit/Sources/CVoxtCore/include/voxtcore.h:
//
//	char *VoxtCoreCall(const char *id, const char *method, const char *params);
//	int   VoxtCoreCancel(const char *id);
//	void  VoxtCoreFree(char *reply);
//
// A call blocks until it is answered (the app calls it off the main
// thread) and returns a JSON reply the caller frees with VoxtCoreFree.
package main

/*
#include <stdlib.h>
*/
import "C"

import (
	"runtime/debug"
	"unsafe"

	"github.com/sgl-project/sglang-omni/Voxt/ios/voxtcore"
)

func init() {
	debug.SetMemoryLimit(32 << 20)
}

var calls voxtcore.Calls

func goString(p *C.char) string {
	if p == nil {
		return ""
	}
	return C.GoString(p)
}

//export VoxtCoreCall
func VoxtCoreCall(id, method, params *C.char) *C.char {
	reply := calls.Call(goString(id), goString(method), []byte(goString(params)))
	return C.CString(string(reply))
}

//export VoxtCoreCancel
func VoxtCoreCancel(id *C.char) C.int {
	if calls.Cancel(goString(id)) {
		return 1
	}
	return 0
}

//export VoxtCoreFree
func VoxtCoreFree(reply *C.char) { C.free(unsafe.Pointer(reply)) }

func main() {}
