//go:build !windows

package appctxapi

func sockTempBase() string { return "/tmp" }
