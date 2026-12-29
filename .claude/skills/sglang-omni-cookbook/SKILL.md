---
name: sglang-omni-cookbook
description: Refactor or review SGLang-Omni model Cookbooks under docs/cookbook. Use for shortening the path to a first result, reusing shared API examples, relocating advanced material, and checking that documentation changes preserve serving behavior and published links.
metadata:
  version: "0.4"
---

# SGLang-Omni Cookbook

Start with the [repository documentation workflow](../../../docs/README.md). For a PR, pin the head and its merge base. Read the model page, the relevant shared guide, and any existing refactor for that page in [the Cookbook tracker](https://github.com/sgl-project/sglang-omni/issues/3926). Open [the reference cases](references/cases.md) for the closest task or a comparable editorial decision.

**Prose-only edits.** When a task asks to simplify wording, edit explanatory prose only. Keep every existing command, code example, and configuration snippet verbatim, in its original section and order. This includes inline commands and flags. Preserve the instructions that say where, when, and under which conditions to run each step. Keep repeated examples in place, even when a shared guide contains an equivalent example. If a command appears incorrect or outdated, flag it separately for review.

## Before you start

1. Claim the page with a comment on [the Cookbook tracker](https://github.com/sgl-project/sglang-omni/issues/3926) that names the page, the branch, and the shared guide it will reuse. Check first that no open PR already refactors it.
2. List the open PRs that change the page or its subpages. Search their changed files, not their titles: a PR can edit the page without naming it in its title or body. There are more than 1,000 open PRs, and `gh` lists at most 100 files of each, so the query also prints every PR whose list was cut short:

   ```bash
   gh pr list --repo sgl-project/sglang-omni --state open --limit 5000 \
     --json number,title,changedFiles,files \
     --jq '.[] | select(any(.files[]; .path | startswith("docs/cookbook/<page>")) or .changedFiles > (.files | length)) | "\(.number) \(.changedFiles) \(.title)"'
   ```

   For each PR with more than 100 files, check its full list with `gh api --paginate repos/sgl-project/sglang-omni/pulls/<number>/files --jq '.[].filename' | grep '^docs/cookbook/<page>'`. Fetch each overlapping PR with `git fetch origin +pull/<number>/head:pr/<number>`, and read what it changes with `git diff $(git merge-base origin/main pr/<number>) pr/<number> -- <path>`. Keep the paragraph or heading each one edits byte-identical so both changes merge. After you commit the refactor, run `git merge-tree --write-tree --name-only HEAD pr/<number>`. It exits 0 when your commit and theirs merge cleanly, and otherwise lists the conflicting files. Comparing `origin/main` with their head leaves your edits out, so it reports a clean merge even when your refactor conflicts. Name those PRs in your PR description.
3. List the pages that link into this one, with and without fragments: `git grep -n "<page-stem>\.\(md\|html\)" -- docs`. Every fragment in that list must still resolve when you are done, through a kept heading or a `<span id>`.
4. Read [the documentation conventions](../../../scripts/docs_review/memory.md) that maintainers enforce in review, for example that cookbooks link to the installation guide instead of pinning platform software versions.
5. Read every default and limit you will keep from its source, not from the old page: the stage or factory config dataclass for `--<stage>.factory.*` options, the request builder for which fields are rejected, and the transcription or speech adapter for the response shape. Note the file for each number so the PR description can cite it.

## Edit the path to a first result

1. Find the installed backend, checkpoint, launch configuration, readiness signal, and smallest supported request. Match the command and request to the checked-in configuration, package extras, CLI, and request implementation at the target revision. Make the advertised result observable, such as a WAV file or a transcript. If a shared example works with substitutions, link to its exact section and name those substitutions, for example "replace the `model` value `Qwen/Qwen3-ASR-1.7B` with `nvidia/nemotron-3.5-asr-streaming-0.6b`".
2. Move repeated protocol, client, and shared option explanations to the guide that already owns them. Use [TTS](../../../docs/basic_usage/tts.md), [ASR](../../../docs/basic_usage/asr.md), [Omni](../../../docs/basic_usage/omni.md), or [Full-Duplex](../../../docs/developer_reference/full_duplex_guide.md) according to the actual route and backend. Before removing a duplicate, check that the linked example supports the same fields and result. Retain unique facts from both copies.
3. Keep readers' model choices, required inputs, model-specific defaults, supported modes, platform differences, and limits with the model. Use an attributed architecture figure with meaningful alt text after the introduction when it helps explain a choice or data flow. Put long tuning, platform, or benchmark material behind specific links when it interrupts the first-use path. Keep short pages self-contained where that is easier to navigate.
4. Link advanced subpages from the model page's **Advanced Guides** section or from the relevant short summaries. Keep the model page as the sole left-sidebar entry for that Cookbook. Follow the Qwen3-TTS pattern by putting `orphan: true` in each advanced subpage's frontmatter, keeping it outside the Sphinx toctrees, and recording the path and reason in `TOCTREE_EXEMPTIONS` in `scripts/check_doc_style.py`.
5. Use the shared page shape unless the page has a reason not to: introduction with the shared-guide link and the page's scope, **Prerequisites**, **Server Configuration** with the launch command and the readiness check, the first request, model-specific sections, a parameter table that lists only model-specific rows and links the shared fields by name, and **Known Limitations**. Write the readiness check as `curl -fS http://localhost:8000/health` with "wait until it returns HTTP 200"; `-f` fails until the server is ready, which `curl -i` does not.
6. Keep sentences under about thirty words and one idea each. Split a sentence that carries two conditions. Do not add a claim you have not read in code or seen in a recorded run, such as how long a download takes or what a first request costs.

## Verify the diff

- Run the checker from the repository root with the merge base, the head, the page, and any subpage that received moved material:

  ```bash
  base=$(git merge-base origin/main HEAD)
  python .claude/skills/sglang-omni-cookbook/scripts/check_cookbook_refactor.py \
    "$base" WORKTREE docs/cookbook/<page>.md [docs/cookbook/<page>/<subpage>.md ...]
  ```

  It fails on a changed fenced block, a changed value cell in a kept table row, a lost anchor that another page or the page itself still links to, a duplicate anchor, and a relative link whose file or fragment does not resolve. A block that gains, loses or reorders a line has changed, even when every old line still appears somewhere on the page. The checker aligns repeated commands with the blocks around them before looking for moves. Replacing either copy in the repeated launch example fails when the original copy is missing and a different block of the same language occupies its place. A missing copy with nothing in its place triggers a removal warning.

  **Human review required.** If the original command appears elsewhere and a new block of the same language takes its place, the checker can mistake a replacement for a move plus an addition. A new block that is still as similar to the original as a changed block, such as the same launch command with another port, fails as an edited copy. Any other new block gets a non-blocking warning with a diff. Inspect both locations and record the outcome in the PR description. A zero exit status alone cannot rule out a replacement. The checker also cannot pair a command that was rewritten past that similarity while its section moved, for example when Launch and the first request move above Tuning and Benchmark and `--model-path` becomes `--config` on the way. The old and new blocks then sit between different kept blocks, so the result is only a `fenced block removed` warning and a `fenced block added` note. Pair every removed warning with the added notes and compare those commands by hand.

  A blank line inside a continued command (after a trailing `\`) splits it in two, so it fails; other blank-line changes are notes.

  Table rows are matched by their first **Parameter**, **Option**, **Flag**, **Argument**, **Name**, **Setting**, **Field**, **Environment variable** or **Factory arg** cell wherever that column sits, and otherwise by the first cell. A row whose name cell is empty, such as the next concurrency of a benchmark group, belongs to the row above it. Rows are split into cells the way the rendered page splits them: a pipe written as `\|`, also inside a code span, stays in its cell, and outer pipes are optional. Names and value cells are compared without code spans, emphasis or links, so a row named `` `top_k` `` and one named `top_k` are the same row, and a markup-only change is a note. Cells are compared by column title, so reordering columns or renaming **Description** to **Usage** does not fail, but swapping two titles above the same cells does. A value column whose title changes in the same position, such as **Default** to **Value**, is a rename: it warns once per table, and its cells are compared under the new title, so a changed value still fails. A value cell is any cell outside a Description, Usage or Notes column, such as the name, type or default.

  Name every subpage that gives or receives material, including one that already existed: the base blocks and rows of every named page that existed are compared together, even when the first page you name is new. The anchor, duplicate anchor and link checks run on every page you name, including a new one, and each message names the page. Links from other documents are resolved from the document that holds them and matched by the full path of the page, so a lost heading on a subpage fails when another page still links to it, and a page that shares its file name with another page is not confused with it. Links include titled links, reference definitions, HTML `href` and links inside directives such as `{note}`, but not links in code fences. A `(label)=` directly above its own heading is one anchor, and a link to the docutils id of a heading, such as `#pip-uv` for "pip / uv", resolves. A label that a `{ref}` role still uses fails when no document defines it any more. The order in which you name the pages does not change the result.

  It warns on removed blocks, removed rows, reworded descriptions, a dropped or renamed column (once per table; a dropped one lists the values it held), and lost anchors nobody links to. It also warns on a block split into several blocks, or several blocks merged into one, when the new blocks keep every old line once and in order on each page. The pieces may be spread over the page and its subpages in any page order, and the warning names the pages. Confirm each warning in the PR description, for example "the `file`, `model` and `stream` rows moved to ASR Model Usage" or "the Type column was dropped; each type follows from the default". A removed row next to an added row with a new name is how a renamed parameter shows: confirm the rename and compare the values by hand. A description that changed only in spacing, markup or a trailing full stop is a note, and so is a block that changed only in blank lines outside a continued command.

  Use `HEAD` instead of `WORKTREE` to check a commit, and `--repo` to point at another checkout. Exit status 2 means nothing was compared: a revision is not a commit in the checkout, often a merge base missing from a shallow clone; git is missing or could not read a file the revision lists, as in a partial clone without lazy fetching; the `--docs-root` is not a directory at the head; a named path is a directory; or a working tree file could not be read. Fix the input and run the checker again. Never read exit status 2 as a pass.

  The checker does not compare prose, including the text of a `{note}`, `{tip}` or other directive whose body is Markdown (the code blocks and tables inside one are compared), a block whose language changed and nothing else, fences indented four or more spaces, tables or fences inside block quotes, table body lines without a pipe, label uses other than one-line `{ref}` roles, a few heading forms (setext headings, emphasis or entities in titles), or pages you did not name; the module docstring lists the rest. The rendered diff below covers those. When the moved blocks were merged into one elsewhere, or the new block in their place is in another language, the new block is only a note, so read the added blocks too.
- Compare launch and request commands before and after. For unchanged behavior, preserve configuration flags, working-directory assumptions, checkpoint or served model IDs, ports, shell continuations, and request fields. For a wheel-based path, verify the extra and required files against the published wheel. Point readers to the matching checkout or config download when a later command needs a repository-only file.
- Run `pre-commit run --all-files` and build the Sphinx HTML with `make -C docs html`. Compare warnings against the merge base and inspect the rendered paths through the changed sections. Verify incoming and outgoing links, old anchors, and the owning toctree. Follow the advanced links from the rendered model page and verify that the sidebar lists only the model page for that Cookbook, including when viewing an advanced subpage. Check that each preserved ID occurs once in the rendered page. Delete `docs/_build` afterwards; a stale build breaks `scripts/check_doc_style.py`.
- Re-run the overlapping-PR search and merge check from **Before you start** with the final heads. Fetch each overlapping PR again, because its head may have moved, and run `git merge-tree --write-tree --name-only HEAD pr/<number>` from your final commit.
- For a changed installation or serving path, use an available authorized backend to check readiness and complete the first request. Record the revision, backend, checkpoint, configuration, and result. Record any path checked only through source or rendering, and never describe a request you did not send as if it ran.
- Review the rendered preview as described in the next section once the PR is open, and again after every push.

## Review the rendered preview

Docs Preview deploys the Docs Check build of the pull request to `https://sgl-project.github.io/sglang-omni/pr-preview/pr-<number>/` and keeps one comment on the PR, headed **Docs preview**. The comment names the head sha it was built from and lists each rendered page that differs from the base, with a `rendered page` link and a `side-by-side diff` link. The diff shows the base and the pull request articles side by side, scrolling in step, with the added, removed, changed and moved blocks highlighted and counted. Review every refactor there before asking for approval. [The CI labels reference](../../../docs/developer_reference/ci_labels.md) has the full rules.

Check recent upstream runs with `gh run list --repo sgl-project/sglang-omni --workflow docs-preview.yaml --limit 3`. A successful run can skip deployment. Check the PR comment and its head SHA to confirm that a preview is available for this revision. If no current preview is available, use the Docs Check artifact or local diff described below.

1. Get a preview. A docs-only PR from a repository owner, member or collaborator gets one at each Docs Check run, because the labeler adds `documentation`. A PR that also changes code, or one from another contributor, needs a maintainer to comment `/preview-docs` after Docs Check succeeds, or an authorized `approved-to-run-ci` label; ask for the command in your review request. A PR that leaves `docs/` unchanged has no preview.
2. Check that the sha in the comment is the PR head. The comment is refreshed on every push, and GitHub Pages takes about a minute to publish. Review only the build of the head you ask reviewers to approve.
3. Open the side-by-side diff of the model page and of each subpage that received material. Walk the highlighted blocks. A `moved` block carries the same text as before. A `changed` block changes wording only, never a command, flag, value or table cell. A `removed` block has a link to where its text now lives, or a reason in the PR description. An `added` block comes from a source file you read or from a recorded run. Compare the counts with the checker's warnings; a removed row or block the checker did not report means the checker was run on the wrong revision or the wrong page.
4. On the rendered page, follow every link in the changed sections, including the shared-guide links, the **Advanced Guides** links and the old fragments from **Before you start**. Check that the sidebar lists only the model page for that Cookbook, on the page and on each subpage. Check that code blocks keep their shell continuations and that tables keep their columns.
5. Record it. Put the diff link, the sha and what you verified on the **Docs Preview** line of the PR description, so reviewers start there. In a PR review, point at the rendered page when it shows the problem better than a source line does.

The preview is built from unreviewed pull request content and is not an approval. It complements the checker, pre-commit, the documentation style checks and any hardware run, and replaces none of them.

When no preview appears, take the diff from Docs Check. Every Docs Check run on a PR that changes `docs/` builds the base and the head and uploads both renderings with the diff as the `docs-html` artifact, kept for seven days. Download it from the run of your head and open `_diff/index.html`:

```bash
gh run list --repo sgl-project/sglang-omni --workflow docs-check.yaml --branch <branch> --limit 1
gh run download <run-id> --repo sgl-project/sglang-omni -n docs-html -D /tmp/docs-html
```

Without a Docs Check run, build both revisions locally and run the same script:

```bash
git worktree add --detach ../omni-docs-base <merge-base>
make -C ../omni-docs-base/docs html
make -C docs html
python .github/scripts/docs_diff.py ../omni-docs-base/docs/_build/html docs/_build/html /tmp/docs-diff
```

Read the pages the checker named. Say in the PR description which of the three you reviewed, and name the Docs Check run in the review request so reviewers can download the same artifact.

## Report

For a refactor, write the PR description from [the template](references/pr_template.md): what moved and where it now lives, what model behavior the page still explains, the source file behind each kept default, the overlapping PRs and how they still merge, and which checks ran with their result. Separate what was verified from source and rendering from what ran on hardware. Link the PR from the tracker comment that claimed the page.

For a PR review, report findings with a file and line, the reader impact, and a concrete fix. Run the checker on the PR head and quote its failures before reading prose. Then read the changed blocks in the Docs Preview side-by-side diff of that head. When the PR has no preview comment, ask for `/preview-docs` if previews are being deployed, or read `_diff/` in the `docs-html` artifact of the head's Docs Check run. Separate confirmed failures from unverified runtime claims.

For a second, independent reading, run the advisory documentation reviewer from #5254 when you have a model file with its API key and a budget file: `python -m scripts.review_docs review --repository . --base-commit <merge-base> --head-commit <head> --pull-request-number <n> --model-file <model.json> --budget-file <budget.json> --ledger <ledger> --output-directory <dir>`. It reads the repository at the head, runs nothing, and writes `report.md` with findings anchored to changed lines. Treat each finding as a lead and confirm it in source or on the rendered page before you report it. It checks facts against code and other docs; it does not compare the base and head page the way the checker does, so run both.
