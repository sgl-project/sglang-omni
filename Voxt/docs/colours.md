# Colours

The colours of the main window, Lab, the menus and every overlay are one set, taken from the design as they are. Do not adjust a value for contrast: descriptions at 50% and group names at 40% are the design's hierarchy. `TestColoursAreTheDesign` checks them.

Tokens are in `app/ui_tokens.go` (`makeTokens`), the greens in `app/ui_palette.go`. A view asks `tok(theme)` for a token, `k.Ink(a)` for the ink at an opacity, `k.Shade(a)` for a shadow. No view names a grey of its own.

## Base

| Token | Light | Dark | For |
| --- | --- | --- | --- |
| `Ink(a)` | rgb(14, 28, 25) | rgb(227, 240, 237) | text, fills, lines, always at an opacity |
| `Shade(a)` | rgb(10, 40, 34), a × .45 | black, a | shadows |
| `Bg` | `#F3F7F5` | `#0F1A19` | the window |
| `Sidebar` | rgba(226, 236, 232, .9) | rgba(14, 27, 25, .9) | the sidebar, Lab's too |
| `Pop` | rgba(255, 255, 255, .97) | rgba(22, 38, 36, .97) | overlays and cards |
| `PopWindow` | rgb(255, 255, 255) | rgb(22, 38, 36) | `Pop` for menus, popovers and sheets in the window: the design blurs what is behind them, which the window cannot |
| `Raised` | `#FFFFFF` | `#182A28` | lifted cards |

A group of rows, a Lab step and an instruction layer (`cardFace`) are white with a .5 px ring outside on light; on dark they are 3.5% ink (a step 4%) with a .5 px line inside.

## Text

| Opacity | For | Light, on a white card | Dark, on the window |
| --- | --- | --- | --- |
| .88 `Text` | body, row titles, button text, page titles | `#2B3735` | `#CAD6D4` |
| .70 `Text70` | icon buttons, tabs, chips | `#56605E` | `#A3B0AD` |
| .50 `Text2` | descriptions, subtitles, values at the right | `#868E8C` | `#798583` |
| .40 `Text3` | sidebar group names, footnotes, ordinals | `#9FA4A3` | `#64706E` |

Now and then: .86 a sidebar item, .80 a segment that is not selected, .55 a list's second line and a group's title, .45 ⓘ, .34 the faintest time, .30 the arrows between steps. The selected segment is the ink itself.

## Fills and lines

.04 a step · .05 a list row under the pointer · .06 other hovers · .07 a segmented control's track, the line between rows · .08 chips, bubbles · .10 buttons, pop-up buttons, keycaps · .12 the selected item · .14 a button under the pointer, a menu's outline · .16 a switch that is off · .20 a pressed button, the selected segment.

## Colour

| Token | Light | Dark |
| --- | --- | --- |
| `Accent` | `#007E68` | `#2BCFAC` |
| `AccentHover`, `AccentPressed` | `#00715D`, `#006653` | `#3ADCB9`, `#24B898` |
| `OnAccent` | `#FFFFFF` | `#03201A` |
| `AccentInk`, green text and icons | `#007E68` | `#5DF0CE` |
| `Live`, status dots | `#12B896` | `#5DF0CE` |
| `AccentSoft`, selected row, menu highlight | rgba(0, 126, 104, .13) | rgba(43, 207, 172, .18) |
| `Lab`, `LabHover` | `#6B4FD8`, `#5A3FC4` | `#B3A3FF`, `#C7B9FF` |
| `LabButton`, `LabButtonHover` | `#6B4FD8`, `#5C40C9` | `#7B5CF0`, `#8A6EF5` |
| `Success` | `#1E9B47` | `#34C759` |
| `Danger` | `#D93025` | `#FF6961` |
| `Warning` | `#B86200` | `#FFB340` |
| `Yellow` | `#8F7400` | `#FFD60A` |

A colour chosen in Settings → Appearance replaces the first seven rows and nothing else, in the overlays as in the window. Its shades are derived so that words on it and in it stay readable (`customBrand`).

## Overlays

They have no colours of their own. Settings → Overlay style → Opacity scales `Pop`: the default 80% draws the design's .97 (`layout.FaceAlpha`).
