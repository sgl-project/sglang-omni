# Contributing

## Pull request checklist

Paste the block below into the pull request description when the change touches `docs/` or claims a performance difference. The documentation review tool reads it as self-reported evidence. It cannot confirm the review for you. A missing item is a maintainer follow-up, not an automatic rejection.

A pull request that does not change `docs/` and does not claim a performance change can omit the block.

Run `pre-commit run --files <changed-files>` before submitting, or `pre-commit run --all-files` when changing repository-wide configuration. Re-run once if the first pass rewrites files. Record the command you actually ran and the result you actually saw.

### Fields

- Purpose: what changed and why.
- Reviewed the final diff: `yes` after you personally read the final diff.
- Checks: the command and the real result.
- Untested: what you did not run, or `none`.
- Performance: `not applicable`, or the measurements below.
- Developer Reference necessity (only when adding a new Developer Reference sidebar H2 entry or page): what concrete developer task it unblocks, why an existing Developer Reference section or page cannot cover it, and confirmation that the content is concise rather than redundant boilerplate.

### Performance measurements

Fill these in when the change claims a speed or quality difference. A documentation correction with no performance claim keeps `Performance: not applicable` and does not need a benchmark.

- Baseline commit:
- Head commit:
- Before:
- After:
- Unit:
- Command:
- Hardware:
- Software:
- Model:
- Dataset:
- Config:
- Load:
- Repeats:
- Raw results:
- Quality:
- Conditions comparable: yes
- Baseline choice:

Use the standard baseline for the workload when it applies: SeedTTS for speech, `docs/developer_reference/omni_offline_bench.md` for offline omni, and Full-Duplex-Bench (`docs/developer_reference/full_duplex_guide.md`, stating the `mps` setting) for realtime full-duplex. If you use a different dataset or setup, say why in Baseline choice.

Before and after values need units, interleaved fresh-server A/B runs on the same hardware, single-device concurrency, a command to reproduce them, and a quality result. Do not split low per-GPU concurrency across multiple servers and report the sum as single-GPU concurrency. Record startup time, memory overhead, low-concurrency regressions, errors, and quality regressions next to any speed change, and do not compare numbers from different hardware, models, datasets, or load.

### Example

```markdown
## Contributor checklist

- Purpose: Fix the install command in the cookbook.
- Reviewed the final diff: yes
- Checks: pre-commit run --all-files — passed
- Untested: none
- Performance: not applicable
```
