# SGLang-Omni Documentation

Most docs live under `docs/` as Markdown cookbooks and guides. Start there if you are new to the codebase.

## Docs Workflow

### Install Dependency

```bash
apt-get update && apt-get install -y pandoc parallel retry
pip install -r requirements.txt
```

### Update Documentation

Edit the Markdown (or RST) under `docs/`.

- Run `pre-commit run --all-files` before opening a PR. Re-run once if the first pass auto-fixes files.
- If the pull request changes `docs/` or claims a performance difference, paste the checklist from [CONTRIBUTING.md](../CONTRIBUTING.md). The fields are self-reported. Missing evidence is a follow-up, not an automatic rejection.
- Preview locally:

```bash
bash serve.sh

# custom port
PORT=8080 make serve
```

- Preview on GitHub: the Docs Preview workflow deploys each Docs Check build of a qualifying PR to `https://sgl-project.github.io/sglang-omni/pr-preview/pr-<number>/` and posts a comment on the PR with the link and, for every page whose rendered text changed, a side-by-side diff against the base under `_diff/`. A PR qualifies when it carries `documentation` (the labeler adds it to docs-only PRs) and its author is a repository owner, member or collaborator, when it carries an authorized `approved-to-run-ci` label, or when a maintainer runs `/preview-docs`. A PR that leaves `docs/` unchanged builds no preview. The preview is refreshed on every push and removed when the PR closes or stops qualifying.

## Style

- Prefer **Markdown** for cookbooks and usage guides. Use notebooks only when the example must be executed in docs CI.
- Prefer relative links (`../get_started/installation.md`), not absolute docs URLs.
- Match existing launch / request examples in neighboring cookbooks.
- Put shared TTS HTTP, Python, and streaming usage in [TTS Model Usage](basic_usage/tts.md). Cookbooks should link to it and keep examples that demonstrate model-specific inputs, capabilities, or behavior.

## Documentation checks

- Use one H1 per Markdown page and headings no deeper than H3. Headings inside fenced code blocks do not count.
- Name Markdown files with lowercase ASCII letters, digits, and underscores, such as `model_v2.md`. Directory names are unrestricted. `docs/README.md` is the only filename exception.
- List each Markdown page in a Sphinx toctree, either in `index.rst` or in the relevant RST or MyST page. Use paths relative to the containing page or start with `/` to resolve from `docs/`. Toctrees accept explicit titles and glob patterns. See `TOCTREE_EXEMPTIONS` in [the checker](../scripts/check_doc_style.py) for pages exempt from this rule.
- Categorize every new page under `docs/developer_reference/` into one of the four existing H2 section toctrees in `docs/developer_reference/sections/` (`architecture_and_runtime.md`, `model_and_feature_guides.md`, `benchmarks_and_profiling.md`, or `contributing_and_ci.md`). Do not add articles directly under `:caption: Developer Reference` in `docs/index.rst` or create additional section files under `docs/developer_reference/sections/`. Enforced by the `doc-style` hook ([checker](../scripts/check_doc_style.py)).
- Give every opening code fence a language or format, such as `python`, `bash`, `text`, or `mermaid`. Close every fence.
- In shell code blocks, the checker verifies that literal `.yaml` and `.yml` paths under `examples/` exist when `--config` and its value share a line. Paths are relative to the repository root. The checker skips variables, placeholders, and local filenames such as `cosmos3.yaml`.
- Keep emoji out of prose, inline code, and URLs. Text presentation is allowed. Only top-level fenced code blocks indented by at most three spaces are exempt from the emoji check.
- Point every relative link and image at a file that exists. A target starting with `/` resolves from `docs/`, any other target from the linking page. Pages move, for example the platform installation guides now live in `docs/other_platforms/`, so update links when you move or delete a file. Links inside code and anchors are not checked. The `doc-links` hook scans all of `docs/` on every commit, because a move can break a page the commit does not touch.

The `doc-style` hook reports violations with file names and line numbers. To run just that hook from the repository root:

```bash
pre-commit run doc-style --all-files
```
