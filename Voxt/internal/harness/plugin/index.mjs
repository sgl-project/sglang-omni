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

export const name = 'voxt-host';
export const inject = ['agents', 'permissionPresets'];

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

export function apply(ctx, { socket: path }) {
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
