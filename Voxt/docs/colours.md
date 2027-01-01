# Colours

The light window uses warm white with white cards. Dark surfaces stay neutral. The pure black appearance uses black for the window, sidebar and menus, with white ink. The accent follows the colour picker in all three appearances.

Tokens are in `app/ui_tokens.go` (`makeTokens`), the greens in `app/ui_palette.go`. A view asks `tok(theme)` for a token, `k.Ink(a)` for the ink at an opacity, `k.Shade(a)` for a shadow. No view names a grey of its own.

## Base

| Token | Light | Dark | For |
| --- | --- | --- | --- |
| `Ink(a)` | rgb(17, 17, 17) | rgb(242, 242, 242) | text, fills, lines, always at an opacity |
| `Shade(a)` | rgb(0, 0, 0), a × .45 | black, a | shadows |
| `Bg` | `#FFFCF5` | `#151515` | the window |
| `Sidebar` | rgba(247, 244, 237, .9) | rgba(28, 28, 28, .9) | the sidebar |
| `Pop` | rgba(255, 255, 255, .97) | rgba(35, 35, 35, .97) | overlays and cards |
| `PopWindow` | rgb(255, 255, 255) | rgb(35, 35, 35) | `Pop` for menus, popovers and sheets in the window: the design blurs what is behind them, which the window cannot |
| `Raised` | `#FFFFFF` | `#232323` | lifted cards |

A group of rows and an instruction layer (`cardFace`) are white with a .5 px ring outside on light; on dark they are 3.5% ink with a .5 px line inside.

## Text

| Opacity | For | Light, on a white card | Dark, on the window |
| --- | --- | --- | --- |
| .88 `Text` | body, row titles, button text, page titles | `#2E2E2E` | `#D8D8D8` |
| .70 `Text70` | icon buttons, tabs, chips | `#585858` | `#B0B0B0` |
| .66 light / .62 dark `Text2` | descriptions, subtitles, values at the right | `#626262` | `#9E9E9E` |
| .61 light / .55 dark `Text3` | sidebar group names, footnotes, ordinals, timestamps | `#6E6E6E` | `#8F8F8F` |

`TestThemeTextContrast` checks the four text levels on the main surfaces after alpha blending. Each needs at least 4.5:1 contrast. Recording controls and current search matches choose black or white ink against the red fill.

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

Settings → Appearance uses the 30 colours from the hat studio. Saved custom colours still work. The accent applies to the window and overlays. Buttons use black or white labels, and links use a shade with at least 4.5:1 contrast on the sidebar in light mode or raised cards in dark mode. Body text stays neutral.

## Overlays

Card tint is optional and independent of the accent. The recording bar, transcription, translation, rewrite and task cards mix the chosen colour into their glass (16% in light mode and 21% in dark mode). The main window stays neutral. Settings → Appearance → Recording bar → Opacity is how opaque `Pop` is drawn, 80% by default (`layout.FaceAlpha`).
