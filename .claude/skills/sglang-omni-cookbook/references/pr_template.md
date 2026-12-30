# PR description template for a Cookbook refactor

The repository's PR description check requires the `## Motivation` and `## Modifications` headings. Keep the other headings from `.github/pull_request_template.md`. Replace every bracketed placeholder; delete a bullet that does not apply rather than leaving it empty. Fill the Docs Preview line after the preview comment appears for the final head, and update it after every push.

```markdown
## Motivation

[Page] repeats the shared [TTS | ASR | Omni] usage and puts [what] before the first request. Part of #3926 (D8 content deduplication, D11 readability).

## Modifications

- Reorders the page to [Prerequisites, Server Configuration, first request, model-specific sections, parameter table, Known Limitations].
- Links [the Python client, SSE streaming, long audio, ...] to [shared guide](docs/basic_usage/[tts|asr|omni].md) and removes the local copies. The shared example works after [one substitution: ...].
- Keeps on the page: [launch command, model-specific parameters, native streaming rules, tuning options, limits].
- Moves [tuning | platform | benchmark] material to [subpage paths] linked from Advanced Guides, with `<span id>` anchors for the old headings.
- Behavior changes: none. Every command, option value and default is byte-identical to the current page. [Or list each changed command, flag or default, why it changed, and the source file or recorded run that confirms the new value.]
- Defaults were read from [source files, for example sglang_omni/models/<model>/stages.py]. The new [response example] follows [adapter or type file].
- Overlapping open PRs: #[number] edits [section]; its paragraph is kept byte-identical and `git merge-tree --write-tree HEAD <its-head>` is clean at both final heads.

## Related Issues

Part of #3926. Refs #2839. [Follows the pattern of #4308 | #4309.]

## Accuracy Test

Documentation only. [No inference was run. | Ran on hardware: revision, backend, checkpoint, configuration and result of the first request.]

Checked from source and rendering only: [the claims no run confirmed, for example the verbose_json example and the realtime session rules].

Verification:

- `python .claude/skills/sglang-omni-cookbook/scripts/check_cookbook_refactor.py <merge-base> HEAD docs/cookbook/<page>.md [subpages]`: 0 failures; warnings: [list each removed row or block and where it lives now, each removed block next to the added block that now holds its command, compared by hand, each reworded description, and each dropped column with why its values are no longer needed].
- `scripts/check_doc_style.py` and `scripts/check_doc_headings.py`: pass.
- Sphinx: [N] warnings on the merge base and [N] on this head, none for the page.
- Inbound links: [list the pages that link here] still resolve.
- Docs Preview: [side-by-side diff link] built from [sha]; [N moved, N changed, N removed, N added] blocks match the checker; links, old fragments and the sidebar checked on the rendered page. [Or: no preview; read `_diff/` in the `docs-html` artifact of Docs Check run [link] for [sha]. | Or: the merge base and head were built locally and compared with `.github/scripts/docs_diff.py`.]

## Benchmark & Profiling

Not applicable.

## Checklist

- [x] Format your code according with pre-commit.
- [ ] Add unit tests.
- [x] Update documentation / docstrings / example tutorials as needed.
- [ ] Provide throughput / latency benchmark results and accuracy evaluation results as needed.
- [x] For reviewers: If you haven't made any contributions to this PR and are only assisting with merging the main branch, please remove yourself as a co-author when merging the PR.
```

After opening the PR, post one comment on #3926 under your claim with the PR number. After it merges, update the page's row in the tracker's verification matrix with the Docs Check run and the serving evidence you actually have.
