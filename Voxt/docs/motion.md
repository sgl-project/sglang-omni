# Motion

How things move in Voxt, on every surface. The numbers are in `app/motion.go`; the toolkit's part is `third_party/mygo-patches/0034-press-and-popup-motion.patch`.

## Principles

1. A control answers within 50 ms of a press: it shrinks to 96.5% and darkens. It acts when it is let go; sliding off it cancels.
2. What appears comes from what opened it. A menu grows from its button, and the card from the recording's bar. Appearing takes 180–420 ms, going 120–200 ms: always less.
3. One thing moves at a time. What it pushes slides along with the same curve.
4. A tooltip waits 0.6 s. Moving on to a neighbour within 1 s shows the next one at once.

## Lengths and curves

| Name | Length | For |
|---|---|---|
| `motionPress` | 80 ms | a control held down |
| `motionQuick` | 160 ms | a colour under the pointer, a tooltip, the tick of Copy |
| `motionBase` | 240 ms | a switch, a segmented control, a card's next line |
| `motionPanel` | 420 ms | a card or a sheet, the pill unfolding |

What comes uses `easeOut`, `cubic-bezier(.22,1,.36,1)`; what goes, `easeIn`, `cubic-bezier(.4,0,1,1)`. No springs.

## Controls

| Control | What it does |
|---|---|
| Button, menu button, shortcut field | 96.5% in 80 ms, back in 160 ms. One wider than 180 points is a row and only darkens |
| Return on a result card | shows the same press on the main button for 110 ms, then acts (`TestReturnPressesTheMainButton`) |
| Switch | the knob slides in 240 ms and is 22 points wide while held |
| Segmented control | the chosen face slides in 240 ms |
| Menu Voxt draws | from its button's corner: opacity, 96% to 100% and 2 points, 180 ms; closes in 120 ms |
| Tooltip | the name and its keys, an em apart; comes in 160 ms, goes in 120 ms |
| Copy | turns into a green tick where it is for 1.3 s; no toast (`TestCopyTicksInPlace`, `TestCopyKeepsTheCard`) |

Context menus and the menus of the menu bar are macOS's own, and move as macOS moves them.

## Keys

- The main button always shows its key; the tooltips of the others say theirs.
- Holding ⌘ for half a second over a result card shows each button's key at its corner (`TestCommandShowsCardKeys`): L language, C copy, R ask, M more. The letters work while the pointer is on the card, so that they can be typed in other apps.

## Moments

- The recording's bar floats in from 4 points lower.
- A card that opens up keeps its foot as it grows, and one that opens down its top (`TestSheetFaceKeepsItsEdge`).
- Inserted text lights up once where the app says where it is; else nothing shows.
- A recorded key drops onto its button, outlined for 0.9 s; one in use shakes and says “Used by X” for 1.8 s (`TestRecordedKeyLands`, `TestKeyRecorderRefuses`).
- The meeting card's controls come one after another, 20 ms apart, and go together.
- A panel dragged onto the screen's centre line or against an edge is felt once on a Force Touch trackpad (`TestAlignmentIsFelt`).
- Recording has a light sound at its start and end, on by default: Settings → General → Sounds when recording starts and stops.

## Less motion

With Reduce motion, in Voxt or in macOS, nothing scales, moves, shakes or comes in turn. Colours and fades stay.
