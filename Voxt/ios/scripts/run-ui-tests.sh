#!/usr/bin/env bash
# Runs the Voxt iOS XCUITest suite on an iOS Simulator against fake_server.py.
#
# Usage:
#   ./Voxt/ios/scripts/run-ui-tests.sh
#   ./Voxt/ios/scripts/run-ui-tests.sh --core
#   ./Voxt/ios/scripts/run-ui-tests.sh --lang en
#   ./Voxt/ios/scripts/run-ui-tests.sh --lang zh-Hans --only test0ModelDiscoveryTransparencyAndDoubleConfirm
#   ./Voxt/ios/scripts/run-ui-tests.sh --lang zh-Hans --result-bundle /path/to/uitest.xcresult
set -euo pipefail

LANG_CODE="zh-Hans"
ONLY_TEST=""
CORE_ONLY=0
RESULT_BUNDLE=""
PORT="${VOXT_FAKE_SERVER_PORT:-18080}"
DD="${VOXT_UITEST_DD:-}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --lang)
      LANG_CODE="$2"
      shift 2
      ;;
    --only)
      ONLY_TEST="$2"
      shift 2
      ;;
    --core)
      CORE_ONLY=1
      shift
      ;;
    --result-bundle)
      RESULT_BUNDLE="$2"
      shift 2
      ;;
    --port)
      PORT="$2"
      shift 2
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

if [[ "$CORE_ONLY" -eq 1 && -n "$ONLY_TEST" ]]; then
  echo "ERROR: --core cannot be combined with --only." >&2
  exit 2
fi

IOS_DIR="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=xcode-cache-flags.sh
source "$IOS_DIR/scripts/xcode-cache-flags.sh"
DD="${DD:-$(voxt_default_derived_data uitest)}"
mkdir -p "$DD"
voxt_print_xcode_cache_summary "$DD"
APP_DIR="$IOS_DIR/App"
FAKE_SERVER="$APP_DIR/UITests/fake_server.py"
SERVER_LOG="${TMPDIR:-/tmp}/voxt-fake-server-${PORT}.log"

SIM_UDID="${SIM_UDID:-$(xcrun simctl list devices booted | awk -F '[()]' '/Booted/{print $2; exit}')}"
if [[ -z "$SIM_UDID" ]]; then
  SIM_UDID="$(xcrun simctl list devices available | awk -F '[()]' '/iPhone|pool-ios/{print $2; exit}')"
  if [[ -z "$SIM_UDID" ]]; then
    echo "ERROR: no available iOS Simulator found." >&2
    exit 1
  fi
  xcrun simctl boot "$SIM_UDID" || true
  xcrun simctl bootstatus "$SIM_UDID" -b
fi

python3 "$FAKE_SERVER" "$PORT" </dev/null >"$SERVER_LOG" 2>&1 &
SERVER_PID=$!
cleanup() {
  kill "$SERVER_PID" 2>/dev/null || true
  wait "$SERVER_PID" 2>/dev/null || true
}
trap cleanup EXIT

sleep 0.4

(cd "$APP_DIR" && xcodegen generate >/dev/null)

XCTEST_ARGS=()
if [[ -n "$ONLY_TEST" ]]; then
  if [[ "$ONLY_TEST" == VoxtUITests* ]]; then
    XCTEST_ARGS+=(-only-testing:"$ONLY_TEST")
  else
    XCTEST_ARGS+=(-only-testing:"VoxtUITests/VoxtUITests/$ONLY_TEST")
  fi
elif [[ "$CORE_ONLY" -eq 1 ]]; then
  XCTEST_ARGS+=(
    -only-testing:VoxtUITests/VoxtUITests/test0TabsShowTheThreeScreens
    -only-testing:VoxtUITests/VoxtUITests/test0KeyboardVisualAndGeometryAudit
    -only-testing:VoxtUITests/VoxtUITests/test0KeyboardInteractiveStateMachine
    -only-testing:VoxtUITests/VoxtUITests/test0OnboardingStepsShowAllFourScreens
    -only-testing:VoxtUITests/VoxtUITests/test0CoreSettingsScreensAndNavigation
    -only-testing:VoxtUITests/VoxtUITests/test0DualRegionNeutralSelection
    -only-testing:VoxtUITests/VoxtUITests/test0ModelDiscoveryTransparencyAndDoubleConfirm
    -only-testing:VoxtUITests/VoxtUITests/test1LanguageModelConnectsToTheServer
    -only-testing:VoxtUITests/VoxtUITests/test2TranslateTypedText
  )
else
  XCTEST_ARGS+=(-only-testing:VoxtUITests)
fi

if [[ -n "$RESULT_BUNDLE" ]]; then
  rm -rf "$RESULT_BUNDLE"
  XCTEST_ARGS+=(-resultBundlePath "$RESULT_BUNDLE")
fi

TEST_RUNNER_VOXT_UI_LANGUAGE="$LANG_CODE" \
TEST_RUNNER_VOXT_FAKE_SERVER="http://127.0.0.1:${PORT}/v1" \
TEST_RUNNER_VOXT_EXPORT_UI_SHOTS_DIR="${VOXT_EXPORT_UI_SHOTS_DIR:-}" \
xcodebuild test \
  -project "$APP_DIR/Voxt.xcodeproj" \
  -scheme Voxt \
  -destination "platform=iOS Simulator,id=$SIM_UDID" \
  -derivedDataPath "$DD" \
  -enableCodeCoverage NO \
  -collect-test-diagnostics never \
  "${VOXT_XCODE_CACHE_FLAGS[@]}" \
  "${XCTEST_ARGS[@]}"
