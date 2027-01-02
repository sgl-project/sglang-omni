import { readFileSync } from "node:fs";
import { DatabaseSync } from "node:sqlite";

import { createAppAuth } from "@octokit/auth-app";
import { Octokit } from "@octokit/rest";
import { SocketModeClient } from "@slack/socket-mode";
import { WebClient } from "@slack/web-api";

import { ApprovalService, parseMention, repository, type Mention, type Policy } from "./approval.ts";

function required(name: string): string {
  const value = process.env[name];
  if (!value) {
    throw new Error(`Missing ${name}`);
  } else {
    return value;
  }
}

const live = process.env.APPROVAL_MODE === "live";
const policy: Policy = JSON.parse(readFileSync("policy.json", "utf8"));
const pilot = live ? required("PILOT_PR") : "";
if (live && !/^[1-9][0-9]{0,8}$/.test(pilot)) {
  throw new Error("Set PILOT_PR to a single authorized pull request number.");
} else if (live && !Object.keys(policy.reviewers).length) {
  throw new Error("Verify the reviewer bot identities before activation.");
} else {
  console.log(live ? `Pilot PR #${pilot}` : "Dry-run enabled");
}
const appId = required("GITHUB_APP_ID");
const privateKey = readFileSync(required("GITHUB_PRIVATE_KEY_FILE"), "utf8");
const app = new Octokit({ authStrategy: createAppAuth, auth: { appId, privateKey } });
const { data: installation } = await app.rest.apps.getRepoInstallation(repository);
if (!installation.app_slug || installation.permissions.pull_requests !== "write") {
  throw new Error("Install the review app with Pull requests write access.");
} else {
  console.log(`GitHub App ${installation.app_slug}, mode ${live ? "live" : "dry-run"}`);
}
const authenticate = createAppAuth({ appId, privateKey, installationId: installation.id });
const github = new Octokit({ request: { timeout: 15000 } });
github.hook.before("request", async options => {
  const { token } = await authenticate({
    type: "installation",
    repositoryNames: [repository.repo],
    permissions: { pull_requests: live ? "write" : "read" },
  });
  options.headers.authorization = `Bearer ${token}`;
});

const slack = new WebClient(required("SLACK_BOT_TOKEN"));
const identity = await slack.auth.test();
if (!identity.user_id || !identity.team_id || identity.team_id !== policy.team || !identity.bot_id) {
  throw new Error("A Slack bot token is required.");
} else {
  console.log(`Connected to Slack team ${identity.team_id}`);
}
const workspace = { botUserId: identity.user_id, teamId: identity.team_id };
const socket = new SocketModeClient({ appToken: required("SLACK_APP_TOKEN") });
const database = new DatabaseSync(live ? "approvals.sqlite" : ":memory:");
const service = new ApprovalService(github, database, `${installation.app_slug}[bot]`, live);
let pending = Promise.resolve();

function reportFailure(error: unknown): void {
  const status = error instanceof Error && "status" in error ? error.status : "unknown";
  console.error("Request failed", status);
}

socket.on("app_mention", async ({ ack, body }: { ack: () => Promise<void>; body: Mention }) => {
  await ack().catch(reportFailure);
  const approval = parseMention(body, workspace, policy);
  if (approval && (approval.action === "pause" || !live || String(approval.number) === pilot)) {
    pending = pending.then(async () => {
      const result = await service.submit(approval);
      const target = approval.action === "approve" ? `#${approval.number} ${approval.commitPrefix}` : "service";
      console.log(`${target} ${result}`);
    }).catch(reportFailure);
  } else {
    console.log("Ignored Slack mention");
  }
});
socket.on("error", reportFailure);

function watchApprovals(): void {
  const watched = database.prepare("SELECT number FROM watched").all();
  for (const row of watched) {
    const number = Number(row.number);
    pending = pending.then(async () => {
      const status = await service.reconcile(number);
      if (status !== "approved") {
        console.log(`#${number} ${status}`);
      } else {
        return;
      }
    }).catch(reportFailure);
  }
}

watchApprovals();
setInterval(watchApprovals, 60_000);
await socket.start();
