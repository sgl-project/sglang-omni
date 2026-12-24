package sglive

import (
	"regexp"
	"slices"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
)

// The gateway's CHECKOUT, CHECKOUT_HOST, REFERENCE and LEAVES (examples/sglive/gateway/executor/actions.py).
// testdata/risk_checkout.json holds both to the same answers.
var (
	// A host label or a path segment of a page where a button buys something, whatever the button says.
	checkoutName = regexp.MustCompile(`(?i)^(?:(?:(?:secure|guest|express)-?)?check-?outs?(?:-?now|-(?:step|external).*)?` +
		`|payments?|pay(?:-?now)?|place-?order)$`)
	checkoutHost = regexp.MustCompile(`^(?:(?:buy|donate|book)\.stripe\.com|cashier\..+)$`)
	// Pages about a checkout, not of one: docs.stripe.com/payments, github.com/actions/checkout.
	referenceName = regexp.MustCompile(`(?i)^(?:docs?|documentation|developers?|help|questions|wiki|github|gitlab|gitee|npmjs)$`)
	// The .html and the ;jsessionid=… of a path segment.
	segmentEnd = regexp.MustCompile(`(?:\.[\p{L}\p{N}_]+)?(?:;.*)?$`)
	// The whole label of a button that leaves a page.
	leaves = regexp.MustCompile(strings.ReplaceAll(
		`(?i)^W*(?:(?:go )?back(?: to .*)?|cancel|close|返回.*|取消|关闭)W*$`, "W", `[^\p{L}\p{N}_]`))
)

// checkoutPage reports whether a page is a checkout or payment page, by its
// address alone: the gateway's is_checkout.
func checkoutPage(address string) bool {
	scheme, rest, _ := strings.Cut(address, "://")
	if !strings.EqualFold(scheme, "https") && !strings.EqualFold(scheme, "http") {
		return false
	}
	rest, fragment, _ := strings.Cut(rest, "#")
	rest, _, _ = strings.Cut(rest, "?")
	host, path, _ := strings.Cut(rest, "/")
	host, _, _ = strings.Cut(host[strings.LastIndex(host, "@")+1:], ":")
	host = strings.ToLower(host)
	switch {
	case strings.HasPrefix(host, "support."): // only as a host: a charity takes payments at /support/payment
		return false
	case checkoutHost.MatchString(host):
		return true
	}
	// A shop that is one script keeps its route after the #; a plain #payments is a place in the page.
	if strings.HasPrefix(fragment, "/") || strings.HasPrefix(fragment, "!/") {
		route, _, _ := strings.Cut(fragment, "?")
		path += "/" + route
	}
	names := strings.Split(host, ".")
	for _, segment := range strings.Split(strings.ReplaceAll(path, "_", "-"), "/") {
		names = append(names, segmentEnd.ReplaceAllString(segment, ""))
	}
	return slices.ContainsFunc(names, checkoutName.MatchString) && !slices.ContainsFunc(names, referenceName.MatchString)
}

// checkoutPress returns the first of presses that goes on in a checkout page,
// or nil. A button that leaves the page does not.
func checkoutPress(presses []proto.ScreenPressed) *proto.ScreenPressed {
	i := slices.IndexFunc(presses, func(p proto.ScreenPressed) bool {
		return !(p.Control == proto.ScreenButton && leaves.MatchString(p.Name)) && slices.ContainsFunc(p.Pages, checkoutPage)
	})
	if i < 0 {
		return nil
	}
	return &presses[i]
}
