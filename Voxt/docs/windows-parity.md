# Keeping Windows in step with the Mac

Voxt is written for the Mac first. Windows runs the same Go app, the same MyGo UI and the same session code, with its own helper (`helper-windows`) in place of the Swift one. What can drift apart is what each platform does with that code: a request the Mac helper answers and the Windows helper does not, or a feature that is offered on one and not the other. Two tables say where Windows stands, and `internal/archtest` holds both to the code on every pull request, on every platform, so a Mac change that leaves Windows behind fails in the CI its author already runs.

## The helper's requests: `testdata/windows-parity-helper.txt`

Every request of the helper protocol (`proto.Requests`) is either implemented by the Windows helper (its `implementedMethods`, which `helper.hello` sends) or listed in this file, with what a Windows user misses without it. `TestWindowsHelperParity` checks both ways:

- A request added to the protocol for the Mac helper fails until `helper-windows` implements it, or the PR lists it here and says what Windows lacks.
- A request the Windows helper comes to implement fails until its line is removed.

Where the app asks `helper.Status.Has(method)` first, it leaves a listed request out on Windows; where it does not, the call fails, and the file's note says what that costs.

## Features: `testdata/windows-features.tsv`

`testdata/behaviours.tsv` lists what a user can do with Voxt. `windows-features.tsv` has one row for each of its features, with how it stands on Windows:

| windows | Meaning | Note |
|---|---|---|
| `same` | Checked on Windows: it works as on a Mac | optional |
| `differs` | It works on Windows, but not the same way | how |
| `missing` | Windows does not offer it | why |
| `windows-only` | Only Windows has it | what |
| `unchecked` | Nobody has looked yet | none |

`TestWindowsFeatureParity` checks that every feature of `behaviours.tsv` has exactly one row, and that the unchecked ones only shrink: their count is `windowsUncheckedFeatures`. So a PR that adds a feature also says whether Windows has it, and cannot leave it unchecked. When you check a feature on Windows, change its row and lower the count.

## What a Mac change does

- **A new helper request**: implement it in `helper-windows` too, or list it in `windows-parity-helper.txt` (the protocol's other places are in `AGENTS.md`).
- **A new feature**: its row in `behaviours.tsv`, and its row in `windows-features.tsv`: `same` if you checked it on Windows, else `differs` or `missing` with the reason. A feature built on a request Windows lacks is `missing` and names it.
- **A changed view**: render the fixtures on both platforms and compare the pictures by name. The command in [ui-development.md](ui-development.md#render-screenshots-and-check-actions) works on Windows too:

  ```sh
  VOXTNEW_DEMO_SHOTS=/tmp/voxt-shots-windows go test -count=1 -run '^TestMeetingDemoScreenshots$' ./app
  ```

  The fixtures are the same data on both, so a difference between two pictures of the same name is the platform's: its fonts, its key names, or a view that branches on `runtime.GOOS`.

## Closing a gap

A gap closes in its own PR: the Windows code, a test that fails without it, and the row changed to `same` (or its line removed from `windows-parity-helper.txt`).
