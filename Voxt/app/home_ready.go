package main

// Home's readiness list (home_page.go): what is missing before the first
// session (permissions, models, shortcuts), shown until all of it is
// ready.

import (
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
)

// homeReadiness is what is still missing before Voxt works as it should, but for the two models, whose own card says it.
func homeReadiness(c *ui.Context, state *homeViewState, actions homeActions) {
	if len(state.Missing) == 0 {
		return
	}
	t := c.Theme()
	k := tok(t)
	homeSection(c, "home-missing", i18n.N(len(state.Missing), "%d step to go", "%d steps to go", len(state.Missing)), nil, func() {
		rows(c, func() {
			number := 0
			for _, item := range state.Missing {
				inGroup(c, ui.Row(c.Key(item.Key)).Gap(px(t, 10)).AlignItems(ui.Center)).Children(func() {
					if item.Kind == "error" { // broken, not a step
						ui.Icon(c, icons.DangerCircle.Linear).Size(px(t, 18), px(t, 18)).TextColor(k.Danger).Shrink(0)
					} else {
						number++
						homeStepMark(c, number)
					}
					settingText(c, item.Title, "", item.Text).Grow(1).MinWidth(0)
					if item.Fix != "" && ui.Button(c.Key("fix"), item.Action).Label(i18n.T("%s: %s", item.Title, item.Action)).Shrink(0).Clicked() {
						actions.fixHomeReadiness(item.Fix)
					}
				})
			}
		})
	})
}
