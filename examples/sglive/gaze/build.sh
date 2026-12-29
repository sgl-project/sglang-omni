#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p Gaze.app/Contents/MacOS
plutil -lint Info.plist
cp Info.plist Gaze.app/Contents/
swiftc main.swift Tracking.swift Calibration.swift Surface.swift VoiceGaze.swift Tests.swift -o Gaze.app/Contents/MacOS/Gaze
codesign --force --no-strict --sign - Gaze.app
codesign --verify --verbose Gaze.app
Gaze.app/Contents/MacOS/Gaze --test
