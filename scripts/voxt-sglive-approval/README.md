# Voxt and SGLive Slack approvals

A designated reviewer bot mentions the relay after reviewing the exact commit. Use the actual PR number and 8–40 lowercase hex characters of the current head commit. Prefer the full SHA. The example uses fictitious values.

```text
@Omni Approver approve #1234 0123456789abcdef0123456789abcdef01234567
```

Only a fresh, unedited app_mention with matching workspace, channel, Slack user ID, bot ID and app ID can approve. Map each dedicated reviewer bot to its owner's numeric GitHub ID to prevent self-review. Verify who can instruct the bot before enrolling it. A shared bot, an agent posting as a human, a display name or a copied message is insufficient. Confirm that Slack actually delivers the bot mention with all three identifiers in dry-run. If the sender integration does not support that event, leave live mode disabled.

A PR must be open, ready for review, targeting main, awaiting approval, and outside auto-merge and the merge queue. The PR author and every commit author, including co-authors, must be identifiable and different from the reviewer by numeric GitHub ID. Incomplete commit or author lists fail closed. All changed paths, including previous names, must be under `Voxt/` or `examples/sglive/`. Incomplete lists fail closed. A matching instruction authorizes an approval independently of CI. Existing branch checks and the human merge decision stay in place. This service never calls merge, changes repository settings, or runs PR code.

## Local setup

Use Node 24.5+ in a trusted checkout. Run `npm ci --ignore-scripts`, `npm run typecheck`, and `npm test`. The tests use synthetic Slack events, local SQLite and simulated GitHub responses. Keep the ignored local `policy.json`, private key and environment file out of version control. A fresh install needs a policy in this shape with verified IDs.

```json
{
  "team": "T_EXAMPLE",
  "channel": "C_EXAMPLE",
  "operators": ["U_OPERATOR"],
  "reviewers": {
    "U_BOT": {"botId": "B_EXAMPLE", "appId": "A_EXAMPLE", "githubOwnerId": 123456}
  }
}
```

1. [Register a private GitHub App](https://docs.github.com/en/apps/creating-github-apps/registering-a-github-app/registering-a-github-app) under the organization owning the repository. Use [the settings reference](github-manifest.json) with a unique name, webhooks disabled and only Pull requests read and write plus implicit metadata read. Install only on `sgl-project/sglang-omni`. Generate a private key and keep it outside the checkout. The installation ID is discovered at startup. No personal token, Actions changes or branch bypass are needed by the service.
2. [Create a Slack app](https://api.slack.com/apps) from [the Slack manifest](slack-manifest.json) in the designated workspace. Install it, invite it only to the approved private channel and create an app-level token with `connections:write` for [Socket Mode](https://docs.slack.dev/apis/events-api/using-socket-mode/). The bot needs only `app_mentions:read`. No public HTTP endpoint, Slack message history or posting access is required.
3. Create a local `.env` using the names below. Restrict the file and key to the service account. Run `npm start` in the tool directory. Leave dry-run enabled for initial validation. Dry-run uses a repository-scoped read token and an in-memory database.

```dotenv
GITHUB_APP_ID=
GITHUB_PRIVATE_KEY_FILE=
SLACK_APP_TOKEN=
SLACK_BOT_TOKEN=
APPROVAL_MODE=dry-run
PILOT_PR=
```

## Activation and recovery

Run one instance on an always-on host. Verify a real mention from a verified bot owned by a non-author logs `would-approve` without a GitHub write. Confirm self-review and mismatched SHA are rejected. Only after that trial, set `PILOT_PR` to a single authorized test PR number and `APPROVAL_MODE=live`, then restart. Keep merges on hold. Record the initial REVIEW_REQUIRED status and confirm no other approval was submitted during the trial. Verify the App appears as reviewer and GitHub reports `APPROVED` with the required review satisfied. If it logs `check-review-decision`, inspect GitHub directly. A posted review alone does not prove that the ruleset counted it. Dismiss the test approval and verify REVIEW_REQUIRED returns. Do not merge the test PR. Preserve the existing repository settings.

Live mode persists Slack event IDs and tracked PRs in `approvals.sqlite`. Preserve that file across restarts. The service checks for a changed head immediately after a write, on restart and every minute. It dismisses only approvals it relayed for the old commit. Polling leaves a window after a push and cannot revoke approvals while offline. A human must compare the approval SHA with the current head and verify required checks before merging. Slack edits and deletions do not revoke an approval. Dismiss it in GitHub if necessary.

Logs contain decisions, not private message contents. After a network error, check the PR before sending a fresh instruction. An enrolled human operator can send `@Omni Approver pause` in the same channel to block subsequent approvals. A pause is accepted even when delayed delivery makes the event too old for an approval. Verify the pause in the service log. In-flight requests may finish. A live pause persists across restarts and does not stop stale review monitoring. There is no Slack resume command. If the relay is unavailable, stop the process or suspend the installation. Dismiss outstanding approvals directly in GitHub. Reverting this tool in git alone does not stop a running instance. Dry-run never dismisses existing reviews.
