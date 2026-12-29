//go:build !voxt_preview

// Package edition names the storage, credential and registration namespaces
// that must change together in a side-by-side local build.
package edition

const (
	Preview  = false
	Name     = "Voxt"
	Profile  = "VoxtNew"
	BundleID = "dev.hehehai.voxtnew"
	Scheme   = "voxtnew"
)
