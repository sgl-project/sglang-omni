// A dsh plugin for what the SDK protocol cannot do: put words into the turn that runs, end a turn with
// all it started, and tell what still runs. It answers on a Unix socket, one JSON object a line:
//
//   {"method": "steer", "sessionId", "text"}  -> {"ok": true}; refused when no turn runs: the host prompts instead
//   {"method": "cancel", "sessionId"}         -> {"cancelling": true}, then {"ok": true} once all work has ended
//   {"method": "status", "sessionId"}         -> {"ok": true, "was": "idle", "subagents": ["idle"], "jobs": ["id"]}
//   {"method": "more", "words", "selection"}  -> what the user says or attaches in a turn, before the model gets it
//   {"method": "why", "agent", "call", "text"} -> what the model is told when that call is refused next
//
// It also gives a conversation that is opened again the permission mode of this start: its log holds the one it began
// with, which the runtime would go on with.
//
// It uses the runtime's inside (ctx.agents, ctx.jobs, ctx.permissionPresets), validated per desktop release.
import { AsyncLocalStorage } from 'node:async_hooks';
import { homedir } from 'node:os';
import { fileURLToPath } from 'node:url';
import { lstatSync, mkdirSync, readFileSync, realpathSync, writeFileSync } from 'node:fs';
import { basename, dirname, isAbsolute, relative, resolve } from 'node:path';
import { createServer } from 'node:net';
import { createHash, randomUUID } from 'node:crypto';
import { createInterface } from 'node:readline';
import { callKey } from './approval.mjs';
import { createKnown } from './known.mjs';
import { originals, recover } from './originals.mjs';

export const name = 'voxt-host';
export const inject = ['agents', 'permissionPresets', 'fs', 'subprocess'];

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

// The tool that runs a command: bash on a Mac, pwsh (PowerShell) on Windows.
const shellTool = (name) => name === 'bash' || name === 'pwsh';

// Use the same deny rules for both permission presets. Keep the SDK's
// workspace write policy in the same profile: macOS rejects nested sandboxes.
export function protect(ctx, roots, cwd, pluginDir) {
  // Windows paths are case-insensitive too, with their own separator. Its
  // commands keep to the task folder in DeepSeek's own sandbox, which takes
  // no list of private folders: only the file tools are kept from them there.
  const windows = process.platform === 'win32', sep = windows ? '\\' : '/';
  if (!Array.isArray(roots) || !roots.length || roots.some(path => !isAbsolute(path) || path === '/' || windows && /^[A-Za-z]:\\?$/.test(path))) {
    throw Error('Missing private task paths');
  }
  const dataPath = path => windows ? path : path.replace(/^\/System\/Volumes\/Data(?=\/|$)/i, '') || '/';
  const key = path => dataPath(path).normalize().toLowerCase() + sep;
  const denied = roots.map(key);
  const check = path => {
    const file = key(path);
    if (denied.some(root => file.startsWith(root))) throw Error('Private files are unavailable to tasks. Stop and ask the user to complete this step.');
  };
  // A new file may not exist yet. Resolve its nearest existing parent
  // as well so an alias to a private directory cannot hide the target.
  const checkPath = path => {
    const full = resolve(path);
    check(full);
    let base = full;
    for (;;) {
      try {
        const real = resolve(realpathSync.native(base), relative(base, full));
        check(real);
        return real;
      } catch (error) {
        if (error.code !== 'ENOENT' && error.code !== 'ENOTDIR') throw error;
        const parent = dirname(base);
        if (parent === base) throw error;
        base = parent;
      }
    }
  };
  const fs = ctx.fs;
  const workspace = realpathSync.native(cwd);
  const root = dataPath(workspace);
  const same = windows ? path => path.toLowerCase() : path => path;
  const inside = path => same(dataPath(path)) === same(root) || same(dataPath(path)).startsWith(same(root) + sep);
  const grants = new WeakMap();
  const dispatch = new AsyncLocalStorage();
  // Only direct, absolute invocations of a single installed tool qualify.
  // Never make the containing directory or a symlink target readable.
  const home = realpathSync.native(homedir());
  const toolDir = /^(?:bin|\.local\/bin|\.cargo\/bin|go\/bin|\.nvm\/versions\/node\/v[0-9]+\.[0-9]+\.[0-9]+\/bin|\.pyenv\/versions\/[0-9]+\.[0-9]+\.[0-9]+\/bin)$/;
  function executable(command) {
    if (windows) return; // a home tool is a Mac's: bash runs it
    if (typeof command !== 'string' || !/^\/[\w./+-]+(?: +[\w./+=:@-]+)*$/.test(command)) return;
    const path = command.split(' ', 1)[0];
    if (!toolDir.test(relative(home, dirname(path))) || inside(path)) return;
    try {
      if (checkPath(path) !== path) return;
      const info = lstatSync(path, { bigint: true });
      if (!info.isFile() || info.nlink !== 1n || info.uid !== BigInt(process.getuid()) ||
          !(info.mode & 0o100n) || (info.mode & 0o6022n)) return;
      return { path, version: [info.dev, info.ino, info.ctimeNs].join(':') };
    } catch { return; }
  }
  // The file tools that change a file. The SDK looks at the file first.
  const writes = new Set(['write', 'edit']);
  // askOnce asks the user about this one call through Voxt: undefined when
  // allowed, else what the call gets instead.
  async function askOnce(scope, exec, reason) {
    const { signal, agent, callId } = exec;
    if (signal.aborted) return { kind: 'cancel' };
    let cancel;
    const interrupted = new Promise(resolve => {
      cancel = () => resolve('cancelled');
      signal.addEventListener('abort', cancel, { once: true });
    });
    try {
      const approval = ctx.waterfall(scope, 'approval/request', {
        agent, signal, callId, toolName: exec.name, reason,
      }, () => Promise.resolve('unavailable'));
      const result = await Promise.race([approval, interrupted]);
      if (signal.aborted) return { kind: 'cancel' };
      if (result !== 'allowed-once') return { kind: 'deny', reason: 'Access declined. Stop.' };
    } finally {
      signal.removeEventListener('abort', cancel);
    }
  }
  // namesOutside reports a PowerShell command that names a place outside
  // the task folder: a path on a drive or a share, .. out of the folder,
  // the home folder or an environment variable, or a provider drive. It
  // reads the text only, so it is a prompt for the user, not a sandbox.
  const namesOutside = command => {
    if (/(^|[\s'"(=,;|])~(?=$|[\s'"\\/])|\$home\b|\$\{?env:|%[a-z_][\w()]*%|\[(system\.)?environment\]|\b(hkcu|hklm|hkcr|hku|hkcc|env|registry|cert|variable|wsman):/i.test(command)) return true;
    for (const [, single, double, bare] of command.matchAll(/'([^']*)'|"([^"]*)"|([^\s'"]+)/g)) {
      const word = single ?? double ?? bare;
      if (/^\\\\[^\\]/.test(word) || /(^|[\\/])\.\.($|[\\/])/.test(word) && !inside(resolve(workspace, word.replace(/[;,|)]+$/, '')))) return true;
      const drive = word.match(/(?<![a-z0-9])[a-z]:[\\/].*/i);
      if (drive && !inside(resolve(drive[0].replace(/[;,|)]+$/, '')))) return true;
    }
    return false;
  };
  ctx.on('tools/pre-execute', async function (exec, next) {
    if (writes.has(exec.name)) {
      let path;
      try {
        path = checkPath(fs.processPath(await fs.resolve(exec.arguments.file_path, { signal: exec.signal })));
      } catch {
        return { kind: 'deny', reason: 'File unavailable to tasks.' };
      }
      const gate = await next();
      // Only a write with sandbox_permissions reaches outside, and the user is
      // asked about this exact file: then it may look at it, and at nothing else.
      if (gate.kind !== 'deny' && gate.kind !== 'cancel' && exec.arguments.sandbox_permissions === 'danger-full-access' &&
          !inside(path) && path === exec.arguments.file_path &&
          exec.agent && !exec.parent && !exec.agent.session.header.parentSession && exec.callId) {
        grants.set(exec.token, { path });
      }
      return gate;
    }
    // Windows' sandbox keeps a command's writes in the task folder but not
    // its reads: a command that names a place outside asks first (01).
    if (windows && exec.name === 'pwsh') {
      const gate = await next();
      if (gate.kind !== 'allow' || !namesOutside(String(exec.arguments.command ?? ''))) return gate;
      if (!exec.agent || exec.parent || exec.agent.session.header.parentSession || !exec.callId) {
        return { kind: 'deny', reason: 'Run commands that reach outside the task folder from the main task.' };
      }
      return (await askOnce(this, exec, 'voxt-outside-command')) ?? gate;
    }
    const tool = exec.name === 'bash' && executable(exec.arguments.command);
    if (!tool && exec.name !== 'read') return next();
    let path;
    if (!tool) {
      try {
        const target = await fs.resolve(exec.arguments.file_path, { signal: exec.signal });
        path = checkPath(fs.processPath(target));
      } catch {
        return { kind: 'deny', reason: 'File unavailable to tasks.' };
      }
    }
    const gate = await next();
    if ((!tool && inside(path)) || gate.kind === 'deny' || gate.kind === 'cancel') return gate;
    if (!exec.agent || exec.parent || exec.agent.session.header.parentSession || !exec.callId ||
        (!tool && (path !== exec.arguments.file_path || /[\x00-\x1f\x7f]/.test(path)))) {
      return { kind: 'deny', reason: 'Use an exact absolute path in the main task.' };
    }
    // The unrestricted preset rejects ordinary SDK asks before they
    // reach Voxt. Route through this call's scoped approval channel.
    if (gate.kind === 'allow') {
      const refused = await askOnce(this, exec, tool ? 'voxt-home-tool' : 'voxt-outside-read');
      if (refused) return refused;
    } else if (gate.kind !== 'ask') return { kind: 'deny', reason: 'Access unavailable.' };
    grants.set(exec.token, { path, tool });
    return gate;
  }, { prepend: true });
  ctx.on('tools/execute', (exec, next) => {
    // This waterfall runs only after the SDK has approved the call.
    const grant = grants.get(exec.token);
    grants.delete(exec.token);
    return dispatch.run(grant ?? { name: exec.name }, next);
  }, { prepend: true });
  const checkRead = (path, name) => {
    const real = checkPath(path);
    const current = dispatch.getStore();
    // A subagent starts inside the call that asks for it. The SDK then looks for .git in each parent folder to find
    // the project, and the subagent never runs if that fails. Allow only that stat, which returns no content.
    const parent = dataPath(dirname(real));
    const marker = name === 'stat' && basename(real) === '.git' && same(root + sep).startsWith(same(parent.endsWith(sep) ? parent : parent + sep));
    if (current && !inside(real) && current.path !== real && !marker) {
      throw Error(writes.has(current.name)
        ? 'Writing outside the task folder needs the user\'s approval: write again with sandbox_permissions "danger-full-access" and a justification.'
        : 'Use read and request approval for this file outside the task folder.');
    }
  };
  // lstat takes an unresolved path and optional working directory.
  // The other SDK methods take resolved FsTargets.
  const lstat = fs.lstat.bind(fs);
  fs.lstat = (path, options, ...args) => {
    checkRead(resolve(options?.cwd ?? '.', path));
    return lstat(path, options, ...args);
  };
  const reads = new Set(['readText', 'readBytes', 'readByteRange', 'streamText', 'listDir', 'stat']);
  for (const name of [
    ...reads,
    'writeText', 'writeBytes', 'editText', 'patchText', 'deleteFile', 'moveFile',
  ]) {
    const run = fs[name].bind(fs);
    fs[name] = (target, ...args) => {
      (reads.has(name) ? checkRead : checkPath)(fs.processPath(target), name);
      if (name === 'moveFile') {
        if (!inside(checkPath(fs.processPath(target)))) throw Error('Cannot move files from outside the task folder.');
        checkPath(fs.processPath(args[0]));
      }
      return run(target, ...args);
    };
  }

  if (windows) return;
  // macOS mktemp without a template ignores TMPDIR. Keep its default
  // files in the task directory without opening the user's system temp tree.
  const bin = resolve(pluginDir, 'bin');
  mkdirSync(bin, { mode: 0o700 });
  const mktemp = resolve(bin, 'mktemp');
  writeFileSync(mktemp, `#!/bin/sh
if [ "$#" -eq 0 ] || { [ "$#" -eq 1 ] && [ "$1" = "-d" ]; }; then
  exec /usr/bin/mktemp "$@" "$TMPDIR/tmp.XXXXXXXXXX"
fi
exec /usr/bin/mktemp "$@"
`, { flag: 'wx', mode: 0o700 });

  // Pass paths as data, never as Seatbelt source.
  const params = roots.flatMap((root, i) => ['-D', 'VOXT_PRIVATE_' + i + '=' + root]);
  const paths = roots.map((_, i) => '(subpath (param "VOXT_PRIVATE_' + i + '"))').join(' ');
  params.push('-D', 'VOXT_WORKSPACE=' + workspace, '-D', 'VOXT_HOME=' + home, '-D', 'VOXT_MKTEMP=' + mktemp);
  const rules = exception => ' (deny file-read-data file-write* ' + paths + ')' +
    ' (deny file-read-data file-write-unlink (require-all ' + exception + ' (require-not (literal (param "VOXT_MKTEMP"))) (require-not (subpath (param "VOXT_WORKSPACE")))' +
    // The system's public time zone data. Without it, commands use UTC.
    ' (require-not (subpath "/private/var/db/timezone"))' +
    // Where Xcode's tools are. Without it, each python3 or git call prints errors.
    ' (require-not (regex #"^/private/var/folders/[^/]+/[^/]+/T/xcrun_db$"))' +
    ' (require-any (subpath (param "VOXT_HOME")) (subpath "/Users") (subpath "/Volumes")' +
    ' (subpath "/private/tmp") (subpath "/private/var"))))';
  for (const method of ['spawn', 'spawnTerminal']) {
    const spawn = ctx.subprocess[method].bind(ctx.subprocess);
    ctx.subprocess[method] = (options, ...rest) => {
      let { argv } = options;
      let profile = '(version 1) (allow default)';
      if (argv[0] === 'sandbox-exec' || argv[0] === '/usr/bin/sandbox-exec') {
        if (argv[1] !== '-p' || !argv[2]?.startsWith(profile + ' (deny file-write*)')) {
          throw Error('Unrecognized task sandbox policy');
        }
        profile = argv[2];
        argv = argv.slice(argv[3] === '--' ? 4 : 3);
      }
      const grant = dispatch.getStore()?.tool;
      let exception = '';
      const bindings = [...params];
      if (grant) {
        if (executable(grant.path)?.version !== grant.version) throw Error('The approved tool changed.');
        bindings.push('-D', 'VOXT_TOOL=' + grant.path);
        exception = '(require-not (literal (param "VOXT_TOOL")))';
        profile += ' (deny file-write* (literal (param "VOXT_TOOL")))';
      }
      return spawn({ ...options, argv: ['/usr/bin/sandbox-exec', ...bindings, '-p', profile + rules(exception),
        // Never expose personal Git credentials or global configuration to a task.
        '/usr/bin/env', 'GIT_CONFIG_GLOBAL=/dev/null', 'XDG_CONFIG_HOME=/dev/null', 'TMPDIR=' + workspace + '/',
        'PATH=' + bin + ':' + (options.env?.PATH ?? process.env.PATH), ...argv] }, ...rest);
    };
  }
}

// Preserve any stricter SDK intent. Otherwise bind the replacement to
// the version we backed up, even if someone edits the file during the copy.
export function guard(ctx, backup, enabled) {
  // A patch checks the same intent twice, before and during commit.
  const saved = new WeakMap();
  for (const name of ['write', 'edit', 'delete']) {
    ctx.on('fs/' + name + '-intent', async (target, actor, next) => {
      const intent = await next();
      if (actor?.name !== name && actor?.name !== 'apply_patch') return intent;
      const file = ctx.fs.processPath(target);
      if (!enabled(file, actor, name) || intent?.kind === 'createIfAbsent') return intent;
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

// Strip only previously attested host instructions. A browser choice or
// backup policy from a prior turn must not compete with the current one.
export function promptHistory(step = 256 * 1024) {
  let current;
  const known = new Map();
  function begin(sessionId, description) {
    if (current && current.sessionId !== sessionId) known.clear();
    current = { sessionId, digest: description?.digest, suffixBytes: description?.suffixBytes };
  }
  // Project once into the model input. Keep the SDK replay transcript intact.
  function project(request) {
    const { messages } = request;
    if (!request.sessionId || request.purpose || !Array.isArray(messages)) return request;
    let projected;
    function replace(index, text) {
      const original = messages[index];
      const block = Object.freeze({ ...original.content[0], text });
      projected ??= messages.slice();
      projected[index] = Object.freeze({ ...original, content: Object.freeze([block]) });
    }
    const start = stripInstructions(request, replace) ??
      messages.findLastIndex(m => m?.role === 'user' && m.source?.kind === 'user');
    compactReads(messages, start, replace, step);
    return projected ? Object.freeze({ ...request, messages: Object.freeze(projected) }) : request;
  }
  function stripInstructions({ sessionId, messages }, replace) {
    if (!current?.digest || sessionId !== current.sessionId) return;
    // Steering adds user messages within a running turn. Only the attested
    // host prompt starts a new turn and ages out previous tool results.
    let start, suffix;
    for (let i = messages.length - 1; i >= 0; i--) {
      const m = messages[i];
      if (m?.role !== 'user' || m.source?.kind !== 'user' || !m.id || m.content?.length !== 1 ||
          m.content[0]?.type !== 'text' || typeof m.content[0].text !== 'string') continue;
      // Identical consecutive prompts have the same digest but distinct IDs.
      if (start === undefined && !current.id && known.has(m.id)) break;
      const host = start === undefined ? current : known.get(m.id);
      if (!host || host.id && host.id !== m.id) continue;
      const { text } = m.content[0];
      if (createHash('sha256').update(text).digest('hex') !== host.digest) continue;
      const bytes = Buffer.from(text);
      const end = bytes.length - host.suffixBytes;
      if (end <= 0 || host.suffixBytes && (bytes[end] !== 10 || bytes[end + 1] !== 10)) return;
      if (start === undefined) {
        start = i;
        suffix = bytes.toString('utf8', end);
        current.id = m.id;
        known.set(m.id, current);
        if (known.size > 64) known.delete(known.keys().next().value);
        continue;
      }
      // The same instructions do not compete, and removing them would make the
      // provider charge for the whole last turn again.
      if (bytes.toString('utf8', end) !== suffix) replace(i, bytes.toString('utf8', 0, end));
    }
    return start;
  }
  return { begin, project };
}

function compactReads(messages, current, replace, step) {
  const calls = new Map(), reads = [];
  for (const [index, message] of messages.entries()) {
    if (!Array.isArray(message?.content)) continue;
    if (message.role === 'assistant') {
      calls.clear();
      for (const block of message.content) {
        if (block?.type === 'tool-call' && block.id) calls.set(block.id, calls.has(block.id) ? null : block);
      }
      continue;
    }
    if (message.role !== 'tool') continue;
    const call = calls.get(message.toolCallId);
    calls.delete(message.toolCallId);
    if (!call || message.isError !== false || message.content.length !== 1 ||
        message.content[0]?.type !== 'text' || typeof message.content[0].text !== 'string') continue;
    const { text } = message.content[0];
    if (index >= current && text.length < 512) continue;
    if (shellTool(call.name) && index < current) {
      reads.push({ index, text, kind: 'command output' });
      continue;
    }
    const app = call.name === 'voxt_computer';
    if (!app && call.name !== 'read' && call.name !== 'voxt_browser') continue;
    let args;
    try { args = JSON.parse(call.arguments); } catch { continue; }
    const browser = call.name === 'voxt_browser';
    if ((app || browser) && args?.action !== 'read') continue;
    const target = app ? args.app : browser ? args.url : args?.file_path;
    if (!target || typeof target !== 'string') continue;
    // Parts after the first belong to the same read of the page.
    const laterPart = browser && args.part && args.part !== '1';
    reads.push({ index, app, browser, target, text, laterPart });
  }
  // The provider charges far less for input it has seen before, and one changed
  // block makes it charge for everything after it again. Shorten older reads
  // only in large steps.
  let total = 0, before = 0;
  for (const { index, text } of reads) {
    if (index >= current) total += text.length;
    else before += Buffer.byteLength(text);
  }
  // Completed turns stay as they are too, until they hold more than a step.
  let settled = before > step ? current : 0;
  const enough = Math.floor(total / step) * step - step / 2;
  let passed = 0;
  for (const { index, text } of reads) {
    if (index < current) continue;
    passed += text.length;
    if (passed > enough) break;
    settled = index + 1;
  }
  let apps = 0, pages = 0, files = 0;
  // Keep recent text blocks from completed turns within a shared UTF-8 budget.
  // The current task can still use its full results during this turn.
  const notice = kind => kind ? '[Earlier ' + kind + ' omitted to limit context.]' : '[Earlier read omitted to limit context. Read again if needed.]';
  // Reserve a marker for each older result, keeping shorter results verbatim.
  let remaining = 48 * 1024;
  for (const { index, text, kind } of reads) {
    if (index >= current) break;
    remaining -= Math.min(Buffer.byteLength(text), notice(kind).length);
  }
  const seen = new Map();
  function compact({ index, app, browser, text, laterPart }, later) {
    // File reads must not age out the current page's live controls.
    if ((app ? ++apps : browser ? (laterPart ? pages + 1 : ++pages) : ++files) <= 2) return;
    let replacement;
    if (later !== undefined) {
      replacement = `[Identical read omitted. Same result for this source ${later - index} messages later.]`;
    } else if (browser) {
      // Stale element identifiers cannot be used to click. Retain the page
      // text, media state and labels, including labels absent from body text.
      let page;
      try { page = JSON.parse(text); } catch { return; }
      if (typeof page?.text !== 'string' || !Array.isArray(page.controls) ||
          !page.controls.every(c => Array.isArray(c) && typeof c[2] === 'string')) return;
      const { controls, links, ...rest } = page;
      replacement = JSON.stringify({ ...rest, oldLabels: [...controls.map(c => c[2]), ...(links ?? []).map(l => l[0])] });
    }
    if (replacement && replacement.length < text.length) return replacement;
  }
  for (let i = reads.length - 1; i >= 0; i--) {
    const read = reads[i];
    const { index, app, browser, target, text, kind } = read;
    const key = !kind && text.length >= 512 ? JSON.stringify([app, browser, target, text]) : null;
    const later = seen.get(key);
    const shorter = key ? compact(read, later) : undefined;
    const output = index < settled && shorter || text;
    if (index < current && before > step) {
      // Charge what the model sees. A short string may still be large in UTF-8.
      const extra = Math.max(0, Buffer.byteLength(output) - notice(kind).length);
      if (extra > 0 && extra > remaining) {
        replace(index, notice(kind));
        continue;
      }
      remaining -= extra;
    }
    if (key && later === undefined) seen.set(key, index);
    if (output !== text) replace(index, output);
  }
}

// A tool can run before the SDK delivers assistant/message to Go. Close
// dispatch synchronously, then let Session handle cancellation and the UI.
// Keep thresholds aligned with internal/harness/usage.go.
export function guardUsage(ctx) {
  let turn;
  const reset = () => { turn = { unmetered: 0, stopped: false }; };
  reset();
  ctx.on('llm/stream', async function* (options, next) {
    const current = turn;
    if (current.stopped) {
      yield { type: 'finish', reason: { kind: 'aborted', failure: { code: 'ABORTED', message: 'Too many responses without usage data' } } };
      return;
    }
    let tokens;
    for await (const chunk of next()) {
      // A usage chunk replaces any earlier estimate in this response.
      if (chunk.type === 'usage') tokens = chunk.usage.totalTokens;
      if (chunk.type === 'finish' && !options.purpose && options.sessionId &&
          !(Number.isSafeInteger(tokens) && tokens > 0) && ++current.unmetered >= 25) {
        current.stopped = true;
      }
      yield chunk;
    }
  }, { prepend: true });
  ctx.on('tools/pre-execute', async (_, next) => {
    const current = turn;
    if (current.stopped) return { kind: 'cancel' };
    const gate = await next();
    return current !== turn || current.stopped ? { kind: 'cancel' } : gate;
  }, { prepend: true });
  // The SDK resolves permission prompts after pre-execute. Recheck the
  // guard in case another agent reached the unmetered response limit.
  ctx.inject(['tools'], scope => {
    scope.tools.guard(() => turn.stopped ? 'Too many responses without usage data' : undefined);
  });
  return reset;
}

export function apply(ctx, { socket: path, home, computer, browserLabels }) {
  const resetUsage = guardUsage(ctx);
  const history = promptHistory();
  // whys tells the model why the app refused one call of a tool.
  const turn = { known: createKnown(), whys: new Map() };
  // Agents that were told that some originals cannot be kept: 'denied', then 'read' once the model has the reason.
  const told = new Map();
  ctx.inject(['llm'], scope => {
    const llm = scope.llm;
    if (typeof llm.forAdapter !== 'function') return;
    const project = llm.forAdapter.bind(llm);
    llm.forAdapter = (...args) => {
      const request = history.project(project(...args));
      if (told.has(request.sessionId)) told.set(request.sessionId, 'read');
      // The tools still enforce refusal at dispatch, even for queued calls.
      // Stop advertising them to the model until the next user turn.
      if (!turn.stopped || !Array.isArray(request.tools)) return request;
      const tools = request.tools.filter(t => t.name !== 'voxt_browser' && t.name !== 'voxt_computer');
      return Object.freeze({ ...request, tools: Object.freeze(tools) });
    };
  });
  let endBrowser;
  // One SDK process per conversation. Restrict the actual registry before
  // step capture so removed tools cannot be selected on a retry either.
  let mode = 'normal', release;
  // As a part of the system prompt, the rules are the same for every task and
  // request, so the model service can cache them.
  let rules = '';
  function select(agent) {
    release?.();
    release = undefined;
    if (mode === 'normal') return;
    const allow = [turn.app ? 'voxt_computer' : 'voxt_browser', 'read', 'write', 'edit', 'glob', 'grep', 'ask_user_question'];
    release = agent.ctx.tools.restrict({ allow });
  }
  if (computer) ctx.inject(['tools'], async scope => {
    try {
      endBrowser = await (await import('./computer.mjs')).connect(scope, computer, browserLabels, turn);
    } catch {
      console.error('Optional computer tool unavailable');
    }
  });
  const cwd = process.cwd();
  if (process.platform === 'darwin' || process.platform === 'win32') {
    protect(ctx, JSON.parse(readFileSync(new URL('./private.json', import.meta.url), 'utf8')), cwd, dirname(fileURLToPath(import.meta.url)));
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
  // Without the app's own backups, keep the originals in the task folder.
  if (home) recover(home);
  const kept = originals(cwd, home);
  const changes = ({ name }) => shellTool(name) || /^(?:write|edit|apply_patch|document_\w+)$/.test(name);
  let active = 0;
  ctx.on('tools/pre-execute', async (exec, next) => {
    if (versions || !changes(exec)) return next();
    if (kept.failed) return { kind: 'deny', reason: `The app could not put the original of ${kept.failed} in .trash. Change nothing more and tell the user.` };
    if (shellTool(exec.name) || exec.name.startsWith('document_')) {
      const missing = kept.folder();
      const id = exec.agent?.id;
      if (missing && told.get(id) !== 'read') {
        told.set(id, 'denied');
        return { kind: 'deny', reason: `The app could not keep the original of every file here, for example ${missing}. Before a command that changes or deletes such a file, copy it to .trash/ yourself. Now run the command again.` };
      }
    }
    return next();
  }, { prepend: true });
  ctx.on('tools/execute', async (exec, next) => {
    if (versions || !changes(exec)) return next();
    active++;
    try {
      return await next();
    } finally {
      if (!--active) kept.after();
    }
  }, { prepend: true });
  const inside = (file) => {
    const path = relative(cwd, file);
    return path !== '..' && !path.startsWith('../');
  };
  guard(ctx, (file) => versions ? backup(file) : kept.file(file), (file) => {
    if (!versions) return inside(file) && !relative(cwd, file).startsWith('.trash/');
    if (failed) throw Error('The backup failed. Stop editing.');
    return inside(file);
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
    kept.save();
    return { ok: remaining.every((one) => one.status === 'idle') && running(remaining).length === 0 };
  };

  const answer = async (message) => {
    const { method, sessionId, text } = message;
    if (method === 'toolset') {
      const request = JSON.parse(text);
      if (!['browser', 'chrome', 'normal', 'safari', 'firefox'].includes(request.mode)) return { ok: false };
      history.begin(sessionId, request);
      if (typeof request.rules !== 'string') return { ok: false };
      rules = request.rules;
      kept.end();
      told.clear();
      resetUsage();
      turn.sendAttempted = false;
      mode = request.mode;
      turn.app = mode === 'safari' ? 'com.apple.Safari' : mode === 'firefox' ? 'org.mozilla.firefox' : undefined;
      // The user's own Chrome, for sites that need them, or for all that this turn opens.
      turn.chrome = { session: request.chromeSession, all: mode === 'chrome' };
      turn.stopped = false;
      turn.whys.clear();
      if (request.resumed) turn.known.saw('earlier');
      turn.known.more(request);
      const current = ctx.agents.get(sessionId);
      if (current) select(current);
      return { ok: true };
    }
    if (method === 'more') {
      turn.known.more(message);
      return { ok: true };
    }
    if (method === 'why') {
      turn.whys.set(callKey(message.agent, message.call), text);
      return { ok: true };
    }
    if (method === 'privacy') return { ok: process.platform === 'darwin' || process.platform === 'win32' };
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
    const agent = ctx.agents.get(sessionId);
    if (!agent) return { ok: false, error: 'no such session' };
    const was = agent.status;
    if (method === 'steer') {
      if (was === 'idle') return { ok: false, was };
      agent.steer(Object.freeze({ id: randomUUID(), role: 'user', content: [{ type: 'text', text }], source: { kind: 'user' } }));
      return { ok: true, was };
    }
    if (method === 'cancel') {
      await endBrowser?.();
      return cancel(agent);
    }
    const agents = family(agent);
    const jobs = running(agents).map((job) => job.id);
    // The SDK stays warm across turns. Do not leave the private browser playing
    // media or registered as a user-started service when the task is idle.
    if (method === 'status' && !jobs.length && agents.every((one) => one.status === 'idle')) {
      if (!active) kept.end();
      await endBrowser?.();
    }
    return { ok: true, was, subagents: agents.slice(1).map((one) => one.status), jobs };
  };

  ctx.on('agent/created', ({ agent }) => {
    // A subagent has what the one that started it gave it.
    if (!agent.session.header.parentSession) {
      const { systemPrompt } = agent.ctx;
      systemPrompt.section({ name: 'voxt:rules', order: systemPrompt.getSectionOrder('DEPLOYMENT_PERSONA_SUFFIX'), interpolate: false, text: () => rules });
      select(agent);
    }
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
  ctx.effect(() => () => kept.end(), 'voxt-host.originals');
}
