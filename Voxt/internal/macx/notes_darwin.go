//go:build darwin

package macx

import "github.com/ebitengine/purego/objc"

// ShareNote presents Apple's Notes extension on the app main thread.
// The user picks a destination and saves or cancels. True means the
// extension accepted the request, not that a note was saved.
func ShareNote(text string) bool {
	if text == "" || load() != nil || !objc.Send[bool](class("NSThread"), objc.RegisterName("isMainThread")) {
		return false
	}
	service := class("NSSharingService").Send(objc.RegisterName("sharingServiceNamed:"), pdfNSString("com.apple.Notes.SharingExtension"))
	content := pdfNSString(text)
	if service == 0 || content == 0 {
		return false
	}
	// Even a file URL must remain plain text. Never share a file's contents.
	items := class("NSArray").Send(objc.RegisterName("arrayWithObject:"), content)
	if items == 0 || !objc.Send[bool](service, objc.RegisterName("canPerformWithItems:"), items) {
		return false
	}
	service.Send(objc.RegisterName("performWithItems:"), items)
	return true
}
