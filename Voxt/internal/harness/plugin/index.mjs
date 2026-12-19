// A dsh plugin for what the SDK protocol cannot do: put words into the turn that runs, end a turn with
// all it started, and tell what still runs. It answers on a Unix socket, one JSON object a line:
//
//   {"method": "steer", "sessionId", "text"}  -> {"ok": true}; refused when no turn runs: the host prompts instead
//   {"method": "cancel", "sessionId"}         -> {"cancelling": true}, then {"ok": true} once all work has ended
//   {"method": "status", "sessionId"}         -> {"ok": true, "was": "idle", "subagents": ["idle"], "jobs": ["id"]}
//
// It also gives a conversation that is opened again the permission mode of this start: its log holds the one it began
// with, which the runtime would go on with.
//
// It uses the runtime's inside (ctx.agents, ctx.jobs, ctx.permissionPresets), validated per desktop release.
import { createServer } from 'node:net';
import { randomUUID } from 'node:crypto';
import { createInterface } from 'node:readline';
import { relative } from 'node:path';

export const name = 'voxt-host';
export const inject = ['agents', 'permissionPresets', 'fs', 'tools'];

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

// The SDK already confines ordinary file edits to the workspace and asks
// before widening access. Its workspace policy still permits shell commands
// and file removal. Route these through the same one-call approval channel.
const direct = new Set([
  'read', 'read_image', 'glob', 'grep', 'edit', 'write', 'web_search', 'web_fetch',
  'todo_write', 'ask_user_question', 'present', 'skill', 'get_goal', 'create_goal', 'update_goal',
  'subagent', 'subagent_fork', 'list_agents', 'list_subagent_models', 'send_message', 'wait_agent',
  'job_list', 'job_output', 'job_kill', 'schedule_list', 'schedule_view',
]);

export function requiresApproval({ name, arguments: args }) {
  if (name === 'apply_patch') {
    if (typeof args?.input !== 'string') return true;
    return args.input.split('\n').some((line) => /^\p{White_Space}*\*\*\* (Delete File|Move to):/u.test(line));
  }
  // Newly introduced tools must not inherit permission to run commands.
  return !direct.has(name);
}

// Preserve any stricter SDK intent. Otherwise bind the replacement to
// the version we backed up, even if someone edits the file during the copy.
export function guard(ctx, backup, enabled) {
  // A patch checks the same intent twice, before and during commit.
  const saved = new WeakMap();
  for (const name of ['write', 'edit', 'delete']) {
    ctx.on('fs/' + name + '-intent', async (target, actor, next) => {
      const intent = await next();
      const file = ctx.fs.processPath(target);
      if (!enabled(file, actor, name) || intent?.kind === 'createIfAbsent') return intent;
      if (actor?.name !== name && actor?.name !== 'apply_patch') return intent;
      // In rc.2 Add File and a move destination both use writeText, which
      // can replace an existing file. Leave actual updates to Update File.
      if (actor.name === 'apply_patch' && name === 'write') return { kind: 'createIfAbsent' };
      const info = await ctx.fs.stat(target, actor.signal);
      if (!info && name === 'write') return intent ?? { kind: 'createIfAbsent' };
      if (info?.type !== 'file') throw Error('Expected an existing file');
      let files = saved.get(actor);
      if (!files) {
        files = new Map();
        saved.set(actor, files);
      }
      if (!files.has(file) || files.get(file) !== info.version) {
        await backup(file, name);
        files.set(file, info.version);
      }
      actor.signal?.throwIfAborted();
      return intent ?? (name === 'write' ? { kind: 'replaceIfVersion', version: info.version } : { version: info.version });
    }, { prepend: true });
  }
}

export function apply(ctx, { socket: path }) {
  const cwd = process.cwd();
  const approvals = process.env.DSH_PERMISSION_MODE === 'workspace-write';
  let reviewing = false;
  let confined = false;
  // Each process serves one conversation, including all of its subagents.
  let readOnly = false;
  const refused = 'The user declined or a backup failed. Do not make changes. Explain what stopped.';
  if (approvals) {
    ctx.on('tools/pre-execute', async (exec, next) => {
      const decision = await next();
      if (!reviewing) return decision;
      const { name, agent, arguments: args } = exec;
      if (readOnly && (!direct.has(name) || name === 'write' || name === 'edit')) return { kind: 'deny', reason: refused };
      if (decision.kind !== 'allow') return decision;
      if (confined && (name === 'write' || name === 'edit') && typeof args?.file_path === 'string') {
        const file = relative(cwd, args.file_path);
        if (file === '..' || file.startsWith('../')) return { kind: 'deny', reason: 'Choose a file inside the task folder.' };
      }
      if (!requiresApproval(exec)) return decision;
      // The pinned SDK prompts for this exact escalation in the tool body.
      if ((name === 'bash' || name === 'apply_patch') && args?.sandbox_permissions === 'danger-full-access'
        && ctx.get('sandboxPolicy')?.resolve({ session: agent?.session }).mode === 'workspace-write') return decision;
      if (name === 'bash' && confined) {
        // macOS refuses to nest another sandbox inside the host's sandbox.
        return { kind: 'deny', reason: 'Nested sandbox unavailable. Request approval for this command with sandbox_permissions: danger-full-access and a justification. The outer sandbox remains active.' };
      }
      return { kind: 'ask' };
    }, { prepend: true });
  }
  let failed = false;
  let versions = false;
  const pending = new Map();
  const backup = async (file) => {
    const id = randomUUID();
    let timer;
    try {
      const saved = await new Promise((resolve) => {
        pending.set(id, resolve);
        timer = setTimeout(resolve, 15000, false);
        const params = { id, path: relative(cwd, file) };
        process.stdout.write(JSON.stringify({ jsonrpc: '2.0', method: 'voxt/backup', params }) + '\n');
      });
      if (!saved) {
        failed = true;
        throw Error('Original could not be saved. Stop editing, do not retry with another tool.');
      }
    } finally {
      clearTimeout(timer);
      pending.delete(id);
    }
  };
  guard(ctx, backup, (file, actor) => {
    if (reviewing) {
      if (readOnly) throw Error(refused);
      if (confined || actor?.name === 'apply_patch') {
        const rel = relative(cwd, file);
        if (rel === '..' || rel.startsWith('../')) throw Error('Choose a file inside the task folder.');
      }
    }
    if (!versions) return false;
    if (failed) throw Error('The backup failed. Stop editing.');
    const path = relative(cwd, file);
    return path !== '..' && !path.startsWith('../');
  });

  // An agent, its subagents, and theirs: a session names the one that started it.
  const family = (agent) => {
    const all = [agent];
    for (const one of all) {
      all.push(...ctx.agents.list().filter((other) => !all.includes(other) && other.session?.header?.parentSession === one.id));
    }
    return all;
  };
  const running = (agents) => {
    const jobs = ctx.get('jobs');
    if (!jobs) return [];
    return agents.flatMap(({ id }) => jobs.list(id).filter((job) => job.owner === id && job.status === 'running'));
  };

  const cancel = async (agent) => {
    const agents = family(agent);
    const end = () => {
      const busy = agents.filter((one) => one.status !== 'idle');
      // The cause must be one the runtime knows: with any other the session can no longer be read.
      for (const one of busy) one.cancel({ kind: 'user' });
      return busy.length;
    };
    end();
    for (const job of running(agents)) ctx.get('jobs').kill(job.id, job.owner, 'stopped by the user');
    for (let waited = 0; waited < 3000 && running(agents).length > 0; waited += 50) await sleep(50);
    // The end of a command or of a subagent wakes the agent into a turn of its own a moment later, in which it starts
    // the work again: that turn is ended too, and what the host sends while it ends would be lost with it.
    for (let quiet = 0, waited = 0; quiet < 5 && waited < 3000; waited += 25) {
      quiet = end() ? 0 : quiet + 1;
      await sleep(25);
    }
    // A timeout or a new subagent can leave work for the host to stop.
    const remaining = family(agent);
    return { ok: remaining.every((one) => one.status === 'idle') && running(remaining).length === 0 };
  };

  const answer = async ({ method, sessionId, text }) => {
    if (method === 'versions') {
      failed = false;
      versions = text === 'true';
      return { ok: true };
    }
    if (method === 'saved') {
      const resolve = pending.get(sessionId);
      resolve?.(text === 'ok');
      return { ok: !!resolve };
    }
    if (method === 'review-turn') {
      reviewing = approvals;
      confined = text === 'confined';
      readOnly = false;
      return { ok: reviewing };
    }
    if (method === 'declined') {
      readOnly = true;
      return { ok: reviewing };
    }
    const agent = ctx.agents.get(sessionId);
    if (!agent) return { ok: false, error: 'no such session' };
    const was = agent.status;
    if (method === 'steer') {
      if (was === 'idle') return { ok: false, was };
      agent.steer(Object.freeze({ id: randomUUID(), role: 'user', content: [{ type: 'text', text }], source: { kind: 'user' } }));
      return { ok: true, was };
    }
    if (method === 'cancel') return cancel(agent);
    const agents = family(agent);
    return { ok: true, was, subagents: agents.slice(1).map((one) => one.status), jobs: running(agents).map((job) => job.id) };
  };

  ctx.on('agent/created', ({ agent }) => {
    // A subagent has what the one that started it gave it.
    if (!agent.session.header.parentSession) ctx.permissionPresets.set(agent.session, process.env.DSH_PERMISSION_MODE);
  });

  const server = createServer((socket) => {
    socket.on('error', () => {});
    createInterface({ input: socket }).on('line', async (line) => {
      const reply = await Promise.resolve().then(() => {
        const request = JSON.parse(line);
        if (request.method === 'cancel' && !socket.destroyed) socket.write('{"cancelling":true}\n');
        return answer(request);
      }).catch((error) => ({ ok: false, error: String(error?.message ?? error) }));
      if (!socket.destroyed) socket.write(JSON.stringify(reply) + '\n');
    });
  });
  server.on('error', () => {});
  server.listen(path);
  server.unref();
  ctx.effect(() => () => server.close(), 'voxt-host.socket');
}
