package sglive

import (
	"encoding/json"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
)

// TestCheckout: the gateway's test_client_risk.py reads the same table.
func TestCheckout(t *testing.T) {
	data, err := os.ReadFile("testdata/risk_checkout.json")
	if err != nil {
		t.Fatal(err)
	}
	var table struct {
		Asks       []string `json:"asks"`
		DoesNotAsk []string `json:"does_not_ask"`
		Leaves     []string `json:"leaves"`
		GoesOn     []string `json:"goes_on"`
	}
	if err := json.Unmarshal(data, &table); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name  string
		cases []string
		says  func(string) bool
		want  bool
	}{
		{"asks", table.Asks, checkoutPage, true}, {"does_not_ask", table.DoesNotAsk, checkoutPage, false},
		{"leaves", table.Leaves, leaves.MatchString, true}, {"goes_on", table.GoesOn, leaves.MatchString, false},
	} {
		if len(tc.cases) == 0 {
			t.Errorf("%s is empty", tc.name)
		}
		for _, one := range tc.cases {
			if tc.says(one) != tc.want {
				t.Errorf("%s: %q", tc.name, one)
			}
		}
	}
}

func button(name string, pages ...string) proto.ScreenPressed {
	return proto.ScreenPressed{Control: proto.ScreenButton, Name: name, Pages: pages}
}

// On a checkout page a click asks by the page, unless its button leaves the page.
func TestHandAsksOnACheckoutPage(t *testing.T) {
	const shop, tickets = "https://checkout.shop.test/start", "https://www.shop.test/tickets"
	for name, tc := range map[string]struct {
		labels  []string
		presses []proto.ScreenPressed
		ask     string // empty: it does not ask
	}{
		"a button":                   {[]string{"Start"}, []proto.ScreenPressed{button("Start", shop)}, "Start on a checkout page"},
		"an icon in a link":          {[]string{"Order"}, []proto.ScreenPressed{button("", shop)}, "the arrow without a name on a checkout page"},
		"an icon beside Back":        {[]string{"Back"}, []proto.ScreenPressed{button("Back", shop), button("", shop)}, "the arrow without a name on a checkout page"},
		"a group around the button":  {[]string{"Order"}, []proto.ScreenPressed{button("Start", shop)}, "Start on a checkout page"},
		"a frame in a checkout page": {[]string{"Start"}, []proto.ScreenPressed{button("Start", tickets, shop)}, "Start on a checkout page"},
		"a checkout in a frame":      {[]string{"Start"}, []proto.ScreenPressed{button("Start", shop, tickets)}, "Start on a checkout page"},
		"the second button":          {[]string{"Back"}, []proto.ScreenPressed{button("Back", shop), button("Start", shop)}, "Start on a checkout page"},
		"a risky button":             {[]string{"Pay"}, []proto.ScreenPressed{button("Pay", shop)}, "Pay"},
		"Back":                       {[]string{"Back"}, []proto.ScreenPressed{button("Back", shop)}, ""},
		"another page":               {[]string{"Start"}, []proto.ScreenPressed{button("Start", tickets)}, ""},
		"no page":                    {[]string{"Start"}, nil, ""},
	} {
		var h Hand
		screen := &clickScreen{labels: tc.labels, presses: tc.presses, press: Result{Result: Done}}
		h.Begin("a", screen)
		got := outcome(&h, clicking("v1", "the arrow")).(Result)
		// The gateway tells its model that a confirmed act is over, which a step of a checkout is not.
		risky := tc.ask != "" && !strings.HasSuffix(tc.ask, "on a checkout page")
		if got != (Result{Result: Done, Confirmed: risky}) || screen.asked != tc.ask {
			t.Errorf("%s: %+v, asked %q, want %q", name, got, screen.asked, tc.ask)
		}
	}
}

// A no presses nothing. After an unsure press the next step of the checkout can
// have a button of the same name, so it is asked about and not refused.
func TestHandAsksAgainAfterAnUnsureCheckout(t *testing.T) {
	var h Hand
	screen := &clickScreen{labels: []string{"Continue"}, no: true, press: Result{Result: Unsure}}
	screen.presses = []proto.ScreenPressed{button("Continue", "https://www.shop.test/checkout/shipping")}
	h.Begin("a", screen)
	if got := outcome(&h, clicking("v1", "")); got != refusedFor(errDeclined) || slices.Contains(screen.steps, "press t1") {
		t.Errorf("after a no: %+v, steps %q", got, screen.steps)
	}
	screen.no = false
	if got := outcome(&h, clicking("v1", "")); got != (Result{Result: Unsure}) {
		t.Errorf("the first: %+v", got)
	}
	screen.presses = []proto.ScreenPressed{button("Continue", "https://www.shop.test/checkout/payment")}
	screen.press, screen.asked = Result{Result: Done}, ""
	if got := outcome(&h, clicking("v1", "")); got != (Result{Result: Done}) || screen.asked != "Continue on a checkout page" {
		t.Errorf("the next step: %+v, asked %q", got, screen.asked)
	}
}
