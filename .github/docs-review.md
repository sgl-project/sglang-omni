# Documentation review

Run the local reviewer from a trusted installation with the public commits already available in a Git repository. Keep the PR as Git objects. Run the command from the trusted reviewer directory.

```bash
python -m scripts.review_docs review \
  --repository /path/to/repository \
  --base-commit "$BASE_SHA" --head-commit "$HEAD_SHA" \
  --pull-request-number "$PR_NUMBER" \
  --model-file /path/to/model.json --budget-file /path/to/budget.json \
  --ledger /path/to/reviews.sqlite --output-directory /path/to/report
```

Set `max_tool_rounds` in the model JSON to opt into up to four rounds of read-only lookups. The default is zero. With tools enabled, the first request includes documentation, changed source paths and base rules. Large modified pages can be read on demand when the diff fits but the complete page does not.

- `git_grep` searches for literal text in the pinned head commit.
- `list_files` locates tracked paths using a glob.
- `read_file_lines` reads numbered lines for citations. A search preview alone cannot support a source citation.

A review permits at most eight lookups with 40,000 bytes of output in total. Every model request reserves its estimated cost before dispatch, including calls after lookups, retries and fallback requests. The ledger counts these requests as a single review round. The model has no shell or generic Git command tool.

## Hosted review

The proposed hosted pilot starts with a maintainer entering a PR number in a private workflow on a trusted default branch. That workflow owns its credentials, policy, budget and reports. It reads a pinned public snapshot as data and rechecks the PR before displaying results. No workflow in this change handles public PR events or uploads reports to public runs.

Any future publication step needs separate authorization from a maintainer, explicit selection of individual findings and a fresh comparison of both commits. A changed or closed PR invalidates the review. The local reviewer has no permission or code path for publishing.
