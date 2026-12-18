# Repository memory: sglang-omni documentation conventions

Derived only from review threads on PRs merged before 2026-11-25. These are
conventions maintainers enforce but that are not written in docs/README.md. Treat a violation in
changed lines as a defect when it would mislead or break a reader, and cite the convention.

**Convention pass (required before submitting).** After your own verification, go through the
numbered conventions below one by one, and check each against every changed documentation hunk.
For each convention, decide explicitly whether any hunk violates it; do not stop at the first
problem you found in a hunk.

1. **Installation guides and cookbooks have separate jobs.**
   `docs/other_platforms/installation_<platform>.md` covers installing the platform stack once:
   drivers, runtime, images, the software version mapping, and only those model examples that
   need extra dependencies. Model launch commands, model-specific limits and tuning for a
   platform belong in that model's cookbook under a platform section (e.g. `### Ascend NPU`).
   Flag model recipes added to an installation guide (readers look for them on the model page),
   and installation steps, driver/runtime requirements or pinned versions copied into a
   cookbook (they drift when the guide changes). Source: #2278, #3439, #3932.

2. **Cookbooks do not pin platform software versions.** CANN / torch_npu / SGLang version
   combinations live in the installation guide and change often; a cookbook links to the guide
   instead. That link satisfies CLAIMS_HAVE_EVIDENCE for the version question; do not ask a
   cookbook to list versions. Source: #3439.

3. **Commands use Hugging Face repo ids.** `--model-path` (and checkpoint paths in configs) use
   the repo id, e.g. `OpenMOSS-Team/MOSS-TTS-v1.5`, so the command runs and downloads as-is.
   Paths like `/models/...` or `/home/<user>/...` only exist on the author's machine.
   Source: #2278.

4. **Launch commands reference checked-in configs.** Use `--config examples/configs/<model>*.yaml`
   (or dotted CLI overrides) rather than pasting a YAML block into the page; an inline copy of a
   checked-in config drifts. Source: #2278.

5. **The installation guide's support list must match its recipes.** The `Support status` note
   at the end of `installation_<platform>.md` lists the models that serve on that platform, and
   the guide has a recipe section per model. When a PR adds a model recipe, the note must list
   it; when a model is listed, it needs a recipe. Source: #4051.

6. **Platform installation guides moved.** NPU and XPU guides live in `docs/other_platforms/`;
   links to `docs/get_started/installation_npu.md` (or similar old paths) are broken. Check
   relative links against the current tree. Source: #2278, #3439.

## Developer Reference H2 governance conventions

Explicit repository conventions for keeping `Developer Reference` curated and high-signal:

7. **Developer Reference H2 structure is strictly bounded; additions must justify necessity.**
   `Developer Reference` in `docs/index.rst` is a curated index for contributors, not a catch-all
   for one-off notes. Do not add a new top-level H2 entry to `:caption: Developer Reference` in
   `docs/index.rst` when an existing section (`docs/developer_reference/sections/*.md`, when
   grouped sections are active) or existing page can host the topic. When a PR adds a new page
   under `docs/developer_reference/` or a new `## ` H2 section inside an existing Developer
   Reference page, inspect neighboring pages under `docs/developer_reference/` first; if the PR
   does not justify the purpose and necessity of a new page/H2 section or overlaps an existing
   document, report `DEVELOPER_REFERENCE_H2_SCOPE` with concrete questions asking why the
   addition is necessary and why an existing page cannot cover it.

8. **Developer Reference additions must be concise and free of AI-generated filler.**
   New Developer Reference pages and newly added `## ` H2 sections must deliver concrete,
   non-obvious technical substance (contracts, invariants, code paths, commands, failure modes)
   concisely. Flag `DEVELOPER_REFERENCE_CONCISENESS` when added sections are padded with generic
   AI-style prose (boilerplate `Overview` / `Key Benefits` / `Best Practices` / `Summary`
   sections, vague marketing adjectives, repetitive restatements of obvious code or directory
   trees), quote the bloated lines, and ask what concrete developer value they add or how they
   can be condensed.
