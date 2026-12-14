# Repository memory: sglang-omni documentation conventions (B3b)

Derived only from calibration-split review threads (PRs merged before 2026-11-25). These are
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
   cookbook (they drift when the guide changes). Calibration: #2278, #3439, #3932.

2. **Cookbooks do not pin platform software versions.** CANN / torch_npu / SGLang version
   combinations live in the installation guide and change often; a cookbook links to the guide
   instead. That link satisfies CLAIMS_HAVE_EVIDENCE for the version question; do not ask a
   cookbook to list versions. Calibration: #3439.

3. **Commands use Hugging Face repo ids.** `--model-path` (and checkpoint paths in configs) use
   the repo id, e.g. `OpenMOSS-Team/MOSS-TTS-v1.5`, so the command runs and downloads as-is.
   Paths like `/models/...` or `/home/<user>/...` only exist on the author's machine.
   Calibration: #2278.

4. **Launch commands reference checked-in configs.** Use `--config examples/configs/<model>*.yaml`
   (or dotted CLI overrides) rather than pasting a YAML block into the page; an inline copy of a
   checked-in config drifts. Calibration: #2278.

5. **The installation guide's support list must match its recipes.** The `Support status` note
   at the end of `installation_<platform>.md` lists the models that serve on that platform, and
   the guide has a recipe section per model. When a PR adds a model recipe, the note must list
   it; when a model is listed, it needs a recipe. Calibration: #4051.

6. **Platform installation guides moved.** NPU and XPU guides live in `docs/other_platforms/`;
   links to `docs/get_started/installation_npu.md` (or similar old paths) are broken. Check
   relative links against the current tree. Calibration: #2278, #3439.
