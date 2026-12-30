package meetdetect

import (
	"maps"
	"slices"
)

// slideApps are the apps whose presentation fills the screen.
var slideApps = map[string]string{
	"com.apple.iWork.Keynote":  "Keynote",
	"com.apple.Keynote":        "Keynote",
	"com.microsoft.Powerpoint": "PowerPoint",
	"powerpnt":                 "PowerPoint", // Windows: POWERPNT.EXE, by program
}

// SlideApps are the bundle ids mic.watch looks for a presentation in.
func SlideApps() []string { return slices.Sorted(maps.Keys(slideApps)) }

// SlideAppName is a presentation app's name, "" for another app.
func SlideAppName(bundle string) string { return slideApps[bundle] }
