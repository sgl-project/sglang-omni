import type { DatabaseSync } from "node:sqlite";
import type { Octokit } from "@octokit/rest";

export const repository = { owner: "sgl-project", repo: "sglang-omni" };
const allowedDirectories = ["Voxt/", "examples/sglive/"];
const maxEventAgeSeconds = 300;
const approvalMarker = "Automated approval relayed from Slack";
const pullRequestQuery = `
  query ApprovalTarget($owner: String!, $repo: String!, $number: Int!) {
    repository(owner: $owner, name: $repo) {
      pullRequest(number: $number) {
        state isDraft baseRefName headRefOid changedFiles reviewDecision
        author { login ... on User { databaseId } }
        commits(first: 100) {
          totalCount
          nodes {
            commit {
              authors(first: 100) {
                totalCount
                nodes { user { databaseId } }
              }
            }
          }
        }
        autoMergeRequest { enabledAt }
        mergeQueueEntry { id }
      }
    }
  }`;

interface PullRequest {
  state: "OPEN" | "CLOSED" | "MERGED";
  isDraft: boolean;
  baseRefName: string;
  headRefOid: string;
  changedFiles: number;
  author: { login: string; databaseId?: number } | null;
  commits: {
    totalCount: number;
    nodes: Array<{
      commit: {
        authors: {
          totalCount: number;
          nodes: Array<{ user: { databaseId?: number } | null }>;
        };
      };
    }>;
  };
  reviewDecision: "CHANGES_REQUESTED" | "APPROVED" | "REVIEW_REQUIRED" | null;
  autoMergeRequest: { enabledAt: string } | null;
  mergeQueueEntry: { id: string } | null;
}

export interface Policy {
  team: string;
  channel: string;
  operators: string[];
  reviewers: Record<string, {
    githubOwnerId: number;
    botId: string;
    appId: string;
  }>;
}

export interface Mention {
  team_id: string;
  event_id: string;
  event: {
    type: string;
    channel: string;
    user: string;
    text: string;
    ts: string;
    bot_id?: string;
    app_id?: string;
    subtype?: string;
    edited?: { ts: string };
  };
}

export interface Workspace {
  teamId: string;
  botUserId: string;
}

interface Pause {
  action: "pause";
  eventId: string;
}

interface Approval {
  action: "approve";
  number: number;
  reviewerId: number;
  commitPrefix: string;
  eventId: string;
}

export function parseMention(
  message: Mention,
  workspace: Workspace,
  policy: Policy,
): Approval | Pause | null {
  const { event } = message;
  const reviewer = policy.reviewers[event.user];
  const ageSeconds = Date.now() / 1000 - Number(event.ts);
  const command = /^<@([A-Z0-9]+)> approve #([1-9][0-9]{0,8}) ([a-f0-9]{8,40})$/.exec(event.text);
  if (
    policy.team !== workspace.teamId || event.user === workspace.botUserId ||
    message.team_id !== workspace.teamId || !/^Ev[A-Za-z0-9]+$/.test(message.event_id) ||
    event.channel !== policy.channel || event.type !== "app_mention" ||
    event.edited || (event.subtype !== undefined && event.subtype !== "bot_message")
  ) {
    return null;
  } else if (
    !event.bot_id && !event.app_id && !event.subtype && policy.operators.includes(event.user) &&
    event.text === `<@${workspace.botUserId}> pause`
  ) {
    return { action: "pause", eventId: message.event_id };
  } else if (
    !Number.isFinite(ageSeconds) || ageSeconds < -30 || ageSeconds > maxEventAgeSeconds ||
    !command || command[1] !== workspace.botUserId || !reviewer ||
    !event.bot_id || !event.app_id || event.bot_id !== reviewer.botId || event.app_id !== reviewer.appId ||
    !Number.isSafeInteger(reviewer.githubOwnerId) || reviewer.githubOwnerId <= 0
  ) {
    return null;
  } else {
    return {
      action: "approve", number: Number(command[2]), commitPrefix: command[3],
      reviewerId: reviewer.githubOwnerId, eventId: message.event_id,
    };
  }
}

function eligible(target: PullRequest, approval: Approval): boolean {
  const completeCommitAuthors = target.commits.totalCount === target.commits.nodes.length &&
    target.commits.nodes.length > 0 && target.commits.nodes.every(({ commit }) =>
      commit.authors.totalCount === commit.authors.nodes.length &&
      commit.authors.nodes.length > 0 && commit.authors.nodes.every(({ user }) =>
        !!user?.databaseId && user.databaseId !== approval.reviewerId
      )
    );
  return target.state === "OPEN" && !target.isDraft && target.baseRefName === "main" &&
    target.autoMergeRequest === null && target.mergeQueueEntry === null &&
    target.reviewDecision === "REVIEW_REQUIRED" && target.changedFiles > 0 &&
    !!target.author?.databaseId && target.author.databaseId !== approval.reviewerId &&
    completeCommitAuthors && /^[0-9a-f]{40}$/.test(target.headRefOid) &&
    target.headRefOid.startsWith(approval.commitPrefix);
}

export class ApprovalService {
  readonly github: Octokit;
  readonly database: DatabaseSync;
  readonly botLogin: string;
  readonly live: boolean;

  constructor(github: Octokit, database: DatabaseSync, botLogin: string, live = false) {
    this.github = github;
    this.database = database;
    this.botLogin = botLogin;
    this.live = live;
    database.exec(`
      CREATE TABLE IF NOT EXISTS events (event_id TEXT PRIMARY KEY);
      CREATE TABLE IF NOT EXISTS paused (event_id TEXT PRIMARY KEY);
      CREATE TABLE IF NOT EXISTS watched (number INTEGER PRIMARY KEY, sha TEXT NOT NULL);
    `);
  }

  async target(number: number): Promise<PullRequest> {
    const result = await this.github.graphql<{ repository: { pullRequest: PullRequest } }>(
      pullRequestQuery, { ...repository, number },
    );
    return result.repository.pullRequest;
  }

  async reconcile(number: number, freshCommand = false): Promise<string> {
    const current = await this.target(number);
    const watched = this.database.prepare("SELECT sha FROM watched WHERE number = ?").get(number);
    const stillCurrent = current.state === "OPEN" && !current.isDraft &&
      current.baseRefName === "main" && current.headRefOid === watched?.sha &&
      current.autoMergeRequest === null && current.mergeQueueEntry === null;
    if (!this.live || !watched) {
      return "not-watched";
    } else if (current.state === "MERGED") {
      this.database.prepare("DELETE FROM watched WHERE number = ?").run(number);
      return "merged";
    } else if (stillCurrent && (!freshCommand || current.reviewDecision === "APPROVED")) {
      return current.reviewDecision === "APPROVED" ? "approved" : "check-review-decision";
    } else {
      const pullRequest = { ...repository, pull_number: number };
      const reviews = await this.github.paginate(this.github.rest.pulls.listReviews, {
        ...pullRequest, per_page: 100,
      });
      const relayed = reviews.filter(review =>
        review.user?.login === this.botLogin && review.state === "APPROVED" &&
        review.body?.startsWith(approvalMarker) && review.commit_id === watched.sha
      );
      if (stillCurrent && relayed.length > 0) {
        return "check-review-decision";
      } else {
        for (const review of relayed) {
          await this.github.rest.pulls.dismissReview({
            ...pullRequest, review_id: review.id, message: "The approved PR or commit changed.",
          });
        }
      }
      this.database.prepare("DELETE FROM watched WHERE number = ?").run(number);
      return "invalidated";
    }
  }

  async submit(approval: Approval | Pause): Promise<string> {
    const { eventId } = approval;
    const inserted = this.database.prepare("INSERT OR IGNORE INTO events VALUES (?)").run(eventId);
    if (!inserted.changes) {
      return "duplicate";
    } else if (approval.action === "pause") {
      this.database.prepare("INSERT INTO paused VALUES (?)").run(eventId);
      return "paused";
    } else if (this.database.prepare("SELECT 1 FROM paused").get()) {
      return "paused";
    } else {
      const { number } = approval;
      const previous = this.database.prepare("SELECT sha FROM watched WHERE number = ?").get(number);
      if (previous && await this.reconcile(number, true) !== "invalidated") {
        return "already-tracked";
      } else {
        return this.review(approval);
      }
    }
  }

  private async review(approval: Approval): Promise<string> {
    const { number, reviewerId } = approval;
    const pullRequest = { ...repository, pull_number: number };
    const initial = await this.target(number);
    if (!eligible(initial, approval)) {
      return "ineligible";
    } else {
      const files = await this.github.paginate(this.github.rest.pulls.listFiles, {
        ...pullRequest, per_page: 100,
      });
      const outsideScope = files.some(file =>
        (file.status === "renamed" && !file.previous_filename) ||
        [file.filename, file.previous_filename].some(path =>
          path !== undefined && !allowedDirectories.some(directory => path.startsWith(directory))
        )
      );
      if (files.length !== initial.changedFiles || outsideScope) {
        return "out-of-scope";
      } else {
        const current = await this.target(number);
        if (
          !eligible(current, approval) || current.headRefOid !== initial.headRefOid ||
          current.changedFiles !== initial.changedFiles ||
          current.author?.databaseId !== initial.author?.databaseId
        ) {
          return "changed";
        } else if (!this.live) {
          return "would-approve";
        } else {
          this.database.prepare("INSERT INTO watched VALUES (?, ?)").run(number, current.headRefOid);
          await this.github.rest.pulls.createReview({
            ...pullRequest,
            event: "APPROVE",
            commit_id: current.headRefOid,
            body: `${approvalMarker} for ${current.headRefOid}. Reviewer GitHub ID ${reviewerId}. Final check and merge remain manual.`,
          });
          return this.reconcile(number);
        }
      }
    }
  }
}
