import assert from "node:assert/strict";
import { DatabaseSync } from "node:sqlite";
import { test } from "node:test";

import { Octokit } from "@octokit/rest";

import { ApprovalService, parseMention, type Mention } from "./approval.ts";

const workspace = { teamId: "T1", botUserId: "U0" };
const policy = {
  team: "T1", channel: "C2", operators: ["U2"],
  reviewers: { U1: { githubOwnerId: 81, botId: "B1", appId: "A1" } },
};
const mention: Mention = {
  team_id: "T1", event_id: "Ev123",
  event: {
    type: "app_mention", user: "U1", bot_id: "B1", app_id: "A1", channel: "C2", ts: String(Date.now() / 1000),
    text: "<@U0> approve #42 a1234567",
  },
};
const command = { action: "approve" as const, number: 42, reviewerId: 81, commitPrefix: "a1234567", eventId: "Ev123" };
const sha = command.commitPrefix.padEnd(40, "b");
const target = {
  state: "OPEN", isDraft: false, baseRefName: "main", headRefOid: sha, changedFiles: 1,
  author: { login: "contributor", databaseId: 21 },
  commits: {
    totalCount: 1,
    nodes: [{ commit: { authors: { totalCount: 1, nodes: [{ user: { databaseId: 21 } }] } } }],
  },
  reviewDecision: "REVIEW_REQUIRED", autoMergeRequest: null, mergeQueueEntry: null,
};

test("only fresh, explicit commands from the configured workspace, channel and reviewer count", () => {
  assert.deepEqual(parseMention(mention, workspace, policy), command);
  assert.equal(parseMention({ ...mention, team_id: "T2" }, workspace, policy), null);
  for (const change of [
    { user: "U3" }, { channel: "C3" }, { edited: { ts: "123" } }, { bot_id: "B2" },
    { app_id: "A2" }, { bot_id: undefined }, { app_id: undefined },
    { subtype: "message_changed" }, { ts: "1" }, { text: "<@U0> approve #42" },
    { text: "<@U0> approve #42 a1234567 if CI passes" }, { text: "<@U9> approve #42 a1234567" },
  ]) {
    const event = { ...mention.event, ...change };
    assert.equal(parseMention({ ...mention, event }, workspace, policy), null);
  }
});

function scenario(live = true) {
  const targets = [target];
  const writes: { method: string; path: string; body: Record<string, string> }[] = [];
  const files = [{ filename: "Voxt/app/main.go", status: "modified", previous_filename: "" }];
  const database = new DatabaseSync(":memory:");
  const github = new Octokit({
    request: {
      fetch: async (url: string, options: RequestInit): Promise<Response> => {
        const path = new URL(url).pathname;
        const method = options.method ?? "GET";
        const root = "/repos/sgl-project/sglang-omni/pulls/42";
        if (path === "/graphql" && method === "POST") {
          const pullRequest = targets.length > 1 ? targets.shift() : targets[0];
          return Response.json({ data: { repository: { pullRequest } } });
        } else if (path === root + "/files" && method === "GET") {
          return Response.json(files.map(file => ({ ...file, previous_filename: file.previous_filename || undefined })));
        } else if (path === root + "/reviews" && method === "GET") {
          const review = { state: "APPROVED", commit_id: sha, body: writes[0].body.body };
          return Response.json([
            { ...review, id: 1, user: { login: "human" } },
            { ...review, id: 2, user: { login: "relay[bot]" } },
            { ...review, id: 3, user: { login: "relay[bot]" }, body: "unrelated" },
          ]);
        } else {
          writes.push({ method, path, body: JSON.parse(String(options.body)) });
          return Response.json({ id: 2 });
        }
      },
    },
  });
  const service = new ApprovalService(github, database, "relay[bot]", live);
  return { service, targets, writes, files };
}

test("self-review, stale SHA, drafts, other bases, changes requested and auto-merge all fail closed", async () => {
  for (const change of [
    { author: { login: "renamed", databaseId: command.reviewerId } },
    {
      commits: {
        totalCount: 1,
        nodes: [{
          commit: {
            authors: { totalCount: 1, nodes: [{ user: { databaseId: command.reviewerId } }] },
          },
        }],
      },
    },
    { commits: { totalCount: 2, nodes: target.commits.nodes } },
    {
      commits: {
        totalCount: 1,
        nodes: [{ commit: { authors: { totalCount: 1, nodes: [{ user: null }] } } }],
      },
    },
    { headRefOid: "c".repeat(40) }, { isDraft: true }, { baseRefName: "release" }, { state: "CLOSED" },
    { reviewDecision: "CHANGES_REQUESTED" }, { reviewDecision: "APPROVED" },
    { autoMergeRequest: { enabledAt: "now" } }, { mergeQueueEntry: { id: "queue" } },
  ]) {
    const { service, targets, writes } = scenario();
    Object.assign(targets, { 0: { ...target, ...change } });
    assert.equal(await service.submit(command), "ineligible");
    assert.deepEqual(writes, []);
  }
});

test("incomplete file lists and cross-directory renames cannot bypass scope", async () => {
  for (const change of [
    { previous_filename: "outside/file", status: "renamed" }, { status: "renamed" },
    { filename: "VoxtOther/main.go" }, { filename: ".github/workflows/lint.yaml" }, null,
  ]) {
    const { service, files, writes } = scenario();
    if (change) {
      Object.assign(files[0], change);
    } else {
      files.pop();
    }
    assert.equal(await service.submit(command), "out-of-scope");
    assert.deepEqual(writes, []);
  }
});

test("a push between listing files and submitting prevents approval even with the same prefix", async () => {
  const { service, targets, writes } = scenario();
  targets.push({ ...target, headRefOid: command.commitPrefix.padEnd(40, "d") });
  assert.equal(await service.submit(command), "changed");
  assert.deepEqual(writes, []);
});

test("dry-run makes no review writes", async () => {
  const { service, files, writes } = scenario(false);
  files[0].filename = "examples/sglive/app.py";
  assert.equal(await service.submit(command), "would-approve");
  assert.deepEqual(writes, []);
});

test("approval is pinned, deduplicated, and on push only the relayed review is dismissed", async () => {
  const { service, targets, writes } = scenario();
  targets.push(target, { ...target, reviewDecision: "APPROVED" });
  assert.equal(await service.submit(command), "approved");
  assert.equal(await service.submit(command), "duplicate");
  assert.equal(await service.submit({ ...command, eventId: "Ev456" }), "already-tracked");
  targets[0] = { ...target, headRefOid: "e".repeat(40) };
  assert.equal(await service.reconcile(42), "invalidated");
  assert.deepEqual(writes.map(write => [write.method, write.path]), [
    ["POST", "/repos/sgl-project/sglang-omni/pulls/42/reviews"],
    ["PUT", "/repos/sgl-project/sglang-omni/pulls/42/reviews/2/dismissals"],
  ]);
  assert.equal(writes[0].body.commit_id, sha);
  assert.equal(writes[0].body.event, "APPROVE");
});

test("a push during the review write triggers immediate dismissal", async () => {
  const { service, targets, writes } = scenario();
  targets.push(target, { ...target, headRefOid: "d".repeat(40) });
  assert.equal(await service.submit(command), "invalidated");
  assert.deepEqual(writes.map(write => write.method), ["POST", "PUT"]);
});

test("only human operators can pause and subsequent bot commands cannot resume approval", async () => {
  const event = {
    ...mention.event, text: "<@U0> pause", user: "U2", bot_id: undefined, app_id: undefined,
  };
  const pause = parseMention({ ...mention, event }, workspace, policy);
  assert.ok(pause && pause.action === "pause");
  assert.deepEqual(
    parseMention({ ...mention, event: { ...event, ts: "1" } }, workspace, policy),
    pause,
  );
  assert.equal(parseMention({ ...mention, event: { ...event, user: "U5" } }, workspace, policy), null);
  assert.equal(parseMention({ ...mention, event: { ...event, bot_id: "B1" } }, workspace, policy), null);
  assert.equal(parseMention({ ...mention, event: { ...event, text: mention.event.text } }, workspace, policy), null);
  const { service, writes } = scenario();
  assert.equal(await service.submit(pause), "paused");
  const restarted = new ApprovalService(service.github, service.database, service.botLogin, true);
  assert.equal(await restarted.submit({ ...command, eventId: "Ev456" }), "paused");
  assert.deepEqual(writes, []);
});
