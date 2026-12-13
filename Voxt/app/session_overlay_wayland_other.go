//go:build !linux

package main

func suppressNonInteractiveOverlay() bool { return false }

func preserveOverlayFocus() bool { return false }

func syncWaylandStatus(overlayMode) {}
