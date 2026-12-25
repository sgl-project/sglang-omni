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

// On a checkout page a press asks by the page, unless its button leaves the page.
func TestHandAsksOnACheckoutPage(t *testing.T) {
	const shop, tickets = "https://checkout.shop.test/start", "https://www.shop.test/tickets"
	email := proto.ScreenPressed{Control: proto.ScreenField, Name: "Email", Pages: []string{shop}}
	click := Act{Action: proto.ScreenClick, View: "v1", Control: 3, Element: "the arrow"}
	enter := Act{Action: proto.ScreenKey, View: "v1", Key: "Enter"}
	space := Act{Action: proto.ScreenKey, Key: "Space"}
	for name, tc := range map[string]struct {
		act     Act
		labels  []string
		presses []proto.ScreenPressed
		ask     string // empty: it does not ask
	}{
		"a button":                    {click, []string{"Start"}, []proto.ScreenPressed{button("Start", shop)}, "click Start on a checkout page"},
		"an icon in a link":           {click, []string{"Order"}, []proto.ScreenPressed{button("", shop)}, "click the arrow without a name on a checkout page"},
		"an icon beside Back":         {click, []string{"Back"}, []proto.ScreenPressed{button("Back", shop), button("", shop)}, "click the arrow without a name on a checkout page"},
		"a group around the button":   {click, []string{"Order"}, []proto.ScreenPressed{button("Start", shop)}, "click Start on a checkout page"},
		"a frame in a checkout page":  {click, []string{"Start"}, []proto.ScreenPressed{button("Start", tickets, shop)}, "click Start on a checkout page"},
		"a checkout in a frame":       {click, []string{"Start"}, []proto.ScreenPressed{button("Start", shop, tickets)}, "click Start on a checkout page"},
		"the second button":           {click, []string{"Back"}, []proto.ScreenPressed{button("Back", shop), button("Start", shop)}, "click Start on a checkout page"},
		"a risky button":              {click, []string{"Pay"}, []proto.ScreenPressed{button("Pay", shop)}, "click Pay"},
		"Back":                        {click, []string{"Back"}, []proto.ScreenPressed{button("Back", shop)}, ""},
		"another page":                {click, []string{"Start"}, []proto.ScreenPressed{button("Start", tickets)}, ""},
		"no page":                     {click, []string{"Start"}, nil, ""},
		"Return on a button":          {enter, []string{"Start"}, []proto.ScreenPressed{button("Start", shop)}, "key Enter (Start) on a checkout page"},
		"a spoken Space on a button":  {space, []string{"Start"}, []proto.ScreenPressed{button("Start", shop)}, "key Space (Start) on a checkout page"},
		"Return on an icon":           {enter, nil, []proto.ScreenPressed{button("", shop)}, "key Enter on a checkout page"},
		"Return on Cancel":            {enter, []string{"Cancel"}, []proto.ScreenPressed{button("Cancel", shop)}, ""},
		"Return in a field":           {enter, []string{"Email"}, []proto.ScreenPressed{email}, "key Enter (Email) on a checkout page"},
		"a marked click":              {Act{Action: "click", View: "v1", Control: 3, Element: "the arrow", Ask: true}, []string{"Order"}, []proto.ScreenPressed{button("", shop)}, "click the arrow without a name on a checkout page"},
		"a marked key":                {Act{Action: "key", View: "v1", Key: "Enter", Ask: true}, []string{"Email"}, []proto.ScreenPressed{email}, "key Enter (Email) on a checkout page"},
		"Return in a field with Send": {enter, []string{"Email", "Send"}, []proto.ScreenPressed{email}, "key Enter (Send)"},
	} {
		var h Hand
		screen := &clickScreen{labels: tc.labels, presses: tc.presses, press: Result{Result: Done}}
		h.Begin("a", screen)
		got := outcome(&h, Event{Request: "a", Name: "act", Arguments: tc.act}).(Result)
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
	enter := Event{Request: "a", Name: "act", Arguments: Act{Action: proto.ScreenKey, View: "v1", Key: "Enter"}}
	next := []proto.ScreenPressed{button("Continue", "https://www.shop.test/checkout/payment")}
	for name, tc := range map[string]struct {
		first, second Event
		presses       []proto.ScreenPressed // of the second
		ask           string
	}{
		"the next step":        {clicking("v1", ""), clicking("v1", ""), next, "click Continue on a checkout page"},
		"Return after a click": {clicking("v1", ""), enter, next, "key Enter (Continue) on a checkout page"},
		"a click after Return": {enter, clicking("v1", ""), next, "click Continue on a checkout page"},
		"another page":         {enter, enter, nil, ""},
	} {
		var h Hand
		screen := &clickScreen{labels: []string{"Continue"}, no: true, press: Result{Result: Unsure}}
		screen.presses = []proto.ScreenPressed{button("Continue", "https://www.shop.test/checkout/shipping")}
		h.Begin("a", screen)
		if got := outcome(&h, tc.first); got != refusedFor(errDeclined) || slices.Contains(screen.steps, "press t1") {
			t.Errorf("%s: after a no: %+v, steps %q", name, got, screen.steps)
		}
		screen.no = false
		if got := outcome(&h, tc.first); got != (Result{Result: Unsure}) {
			t.Errorf("%s: the first: %+v", name, got)
		}
		screen.presses, screen.press, screen.asked = tc.presses, Result{Result: Done}, ""
		if got := outcome(&h, tc.second); got != (Result{Result: Done}) || screen.asked != tc.ask {
			t.Errorf("%s: the second: %+v, asked %q", name, got, screen.asked)
		}
	}
}
