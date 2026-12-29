// Until a Windows command sandbox can enforce the same private paths as
// the SDK, expose document operations only, even for resumed sessions.
import { AsyncLocalStorage } from 'node:async_hooks';
import { lstatSync, realpathSync } from 'node:fs';
import { win32 as path } from 'node:path';

export const windowsTools = Object.freeze(['read', 'write', 'edit', 'ask_user_question']);
const refused = 'Use an ordinary document inside the task folder. Do not use another tool.';
const key = name => path.normalize(name).normalize().toLowerCase().replace(/\\+$/, '') + '\\';
const local = name => typeof name === 'string' && /^[a-z]:\\/i.test(name) &&
  !/[:\x00-\x1f<>"|?*]/.test(name.slice(2)) && !/[ .](?:\\|$)/.test(name);
const reserved = /^(?:con|nul|aux|prn|clock\$|conin\$|conout\$|lpt[1-9¹²³]|com[1-9¹²³])(?:\.|$)/i;
const hidden = /^(?:\.git|\.ssh|\.aws|\.gnupg|\.kube|\.dsh|\.codex|\.env(?:\..*)?|\.netrc|\.git-credentials|\.npmrc|desktop\.ini|autorun\.inf)$/i;
const launchable = /\.(?:lnk|url|scf|exe|com|msi|msp|reg|cpl|scr|dll|bat|cmd|ps1|vbs|vbe|wsf|hta|jse)$/i;

export function workspacePolicy(cwd, roots, real = realpathSync.native, stat = lstatSync) {
  if (!Array.isArray(roots) || !roots.length || !roots.every(local) || !local(cwd)) throw Error('Missing private task paths');
  const root = key(real(cwd));
  const privatePaths = roots.map(key);
  if (!local(root) || path.dirname(root) === root || privatePaths.some(p => root.startsWith(p) || p.startsWith(root))) {
    throw Error('Choose a separate task folder.');
  }
  function verify(name, writing = false) {
    // Refuse device/UNC names and alternate streams before any filesystem
    // operation. Never resolve a network name just to check its identity.
    if (typeof name !== 'string' || !name || /^(?:[\\/]|[a-z]:(?![\\/]))/i.test(name)) throw Error(refused);
    const full = path.resolve(cwd, name);
    if (!local(full) || !key(full).startsWith(root)) throw Error(refused);
    const relative = path.relative(cwd, full);
    if (!relative) {
      if (writing) throw Error(refused);
      return;
    }
    if (writing && launchable.test(full)) throw Error(refused);
    let at = cwd;
    for (const part of relative.split('\\')) {
      if (hidden.test(part) || reserved.test(part) || part === '..' || /[. ]$/.test(part)) throw Error(refused);
      at = path.join(at, part);
      const info = stat(at, { throwIfNoEntry: false });
      if (!info) continue;
      if (info.isSymbolicLink() || (!info.isDirectory() && (!info.isFile() || info.nlink !== 1))) throw Error(refused);
      const canonical = key(real(at));
      if (canonical !== key(at) || !canonical.startsWith(root) || privatePaths.some(p => canonical.startsWith(p))) throw Error(refused);
    }
  }
  return verify;
}

export function protectWindows(ctx, roots, cwd) {
  const check = workspacePolicy(cwd, roots);
  const active = new AsyncLocalStorage();
  const fs = ctx.fs;
  ctx.on('tools/pre-execute', async (exec, next) => {
    if (!windowsTools.includes(exec.name)) return { kind: 'deny', reason: refused };
    if (exec.name !== 'ask_user_question') {
      try {
        const file = exec.arguments.file_path;
        const write = exec.name !== 'read';
        check(file, write);
        const resolved = await fs.resolve(file, { signal: exec.signal });
        check(fs.processPath(resolved), write);
      } catch {
        return { kind: 'deny', reason: refused };
      }
    }
    return next();
  }, { prepend: true });
  ctx.on('tools/execute', (exec, next) => {
    if (!windowsTools.includes(exec.name)) throw Error(refused);
    return active.run(true, next);
  }, { prepend: true });
  const reads = ['readText', 'readBytes', 'readByteRange', 'streamText', 'listDir', 'stat'];
  const writes = ['writeText', 'writeBytes', 'editText', 'patchText', 'deleteFile', 'moveFile'];
  for (const name of [...reads, ...writes]) {
    const run = fs[name].bind(fs);
    fs[name] = (target, ...args) => {
      if (active.getStore() || writes.includes(name)) {
        check(fs.processPath(target), writes.includes(name));
        if (name === 'moveFile') check(fs.processPath(args[0]), true);
      }
      return run(target, ...args);
    };
  }
  const lstat = fs.lstat.bind(fs);
  fs.lstat = (file, options, ...args) => {
    if (active.getStore()) check(path.resolve(options?.cwd ?? cwd, file));
    return lstat(file, options, ...args);
  };
  for (const name of ['spawn', 'spawnTerminal']) {
    ctx.subprocess[name] = () => { throw Error('Commands are unavailable for Windows document tasks.'); };
  }
}
