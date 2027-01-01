import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, symlinkSync, unlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import test from 'node:test';
import { commandArgv, protect } from './index.mjs';

// fileLink makes a symbolic link to a file, which Windows lets only users
// with the privilege (Developer Mode) make; without it the test is skipped.
function fileLink(t, target, path) {
  try {
    symlinkSync(target, path);
    return true;
  } catch (error) {
    if (process.platform !== 'win32' || error.code !== 'EPERM') throw error;
    t.skip('a link to a file needs the symbolic link privilege');
    return false;
  }
}

const runner = { voxt: 'C:\\Voxt\\Voxt.exe', list: 'C:\\plugin\\private.json', drive: 'V:' };

function fixture(t, decide = () => 'allowed-once') {
  const dir = mkdtempSync(join(realpathSync(tmpdir()), 'task-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const work = join(dir, 'workspace');
  mkdirSync(work);
  const root = join(work, process.platform === 'win32' ? "private (test) 'quoted'" : 'private (test) "quoted"'); // Windows names have no "
  const file = join(root, 'sample');
  let link = join(work, 'link');
  const other = join(dir, 'workspace-other');
  writeFileSync(other, 'outside');
  const ordinary = root + '-project';
  mkdirSync(root);
  writeFileSync(file, 'private');
  writeFileSync(ordinary, 'public');
  try {
    symlinkSync(file, link);
  } catch (error) {
    // Without the privilege for symbolic links a Windows user can still
    // make a junction: an alias of the private folder.
    if (process.platform !== 'win32' || error.code !== 'EPERM') throw error;
    symlinkSync(root, link, 'junction');
    link = join(link, 'sample');
  }
  const fs = {
    resolve: async path => ({ path: resolve(work, path) }),
    processPath: target => target.path,
    lstat: (path, opts) => resolve(opts?.cwd ?? '.', path),
  };
  const methods = ['readText', 'readBytes', 'readByteRange', 'streamText', 'listDir', 'stat'];
  for (const method of methods) fs[method] = target => readFileSync(target.path, 'utf8');
  for (const name of ['writeText', 'writeBytes', 'patchText', 'editText', 'deleteFile', 'moveFile']) {
    fs[name] = () => 'allowed';
  }
  const subprocess = { spawn: options => options.argv, spawnTerminal: options => options.argv };
  const hooks = {}, prompts = [];
  protect({
    fs, subprocess,
    on(name, fn) { hooks[name] = fn; },
    async waterfall(scope, name, request) {
      assert.equal(scope, hooks);
      assert.equal(name, 'approval/request');
      prompts.push(request);
      return decide();
    },
  }, [root], work, dir, runner);
  const call = file_path => ({
    name: 'read', token: Symbol(), agent: { session: { header: {} } },
    arguments: { file_path }, signal: new AbortController().signal, callId: 'call',
  });
  const gate = (exec, kind = 'allow') => hooks['tools/pre-execute'](exec, async () => ({ kind }));
  return { fs, methods, subprocess, file, link, ordinary, other, call, gate, run: hooks['tools/execute'], prompts };
}

test('private file checks cover aliases and respect directory boundaries', t => {
  const { fs, methods, file, link, ordinary } = fixture(t);
  for (const method of methods) {
    for (const path of [file, link, file.toUpperCase()]) {
      assert.throws(() => fs[method]({ path }), /Private files/);
    }
    assert.equal(fs[method]({ path: ordinary }), 'public');
  }
  assert.throws(() => fs.lstat('sample', { cwd: dirname(file) }), /Private files/);
  assert.throws(() => fs.lstat(link), /Private files/);
  assert.equal(fs.lstat(ordinary), ordinary);
  assert.throws(() => protect({}, []), /Missing private/);
});

test('private file guards cover new files, both move targets and absent children of aliases', t => {
  const { fs, file, ordinary } = fixture(t);
  const alias = ordinary + '-alias';
  symlinkSync(dirname(file), alias, 'junction'); // a folder link any Windows user can make
  const allowed = { path: ordinary };
  for (const path of [file, join(dirname(file), 'new'), join(alias, 'nested', 'new')]) {
    for (const name of ['writeText', 'writeBytes', 'editText', 'patchText', 'deleteFile']) {
      assert.throws(() => fs[name]({ path }), /Private files/);
      assert.equal(fs[name](allowed), 'allowed');
    }
    assert.throws(() => fs.moveFile(allowed, { path }), /Private files/);
    assert.throws(() => fs.moveFile({ path }, allowed), /Private files/);
  }
  assert.equal(fs.moveFile(allowed, { path: ordinary + '.new' }), 'allowed');
});

// Windows commands run in DeepSeek's own sandbox, which takes no private roots.
test('commands keep the workspace policy and receive the same private roots in both modes', { skip: process.platform === 'win32' }, t => {
  const { subprocess, file, link, ordinary, other } = fixture(t);
  const policy = '(version 1) (allow default) (deny file-write*)';
  for (const spawn of [subprocess.spawn, subprocess.spawnTerminal]) {
    assert.throws(() => spawn({ argv: ['sandbox-exec', '-f', 'unknown'] }), /Unrecognized/);
    for (const prefix of [[], ['sandbox-exec', '-p', policy], ['sandbox-exec', '-p', policy, '--']]) {
      const argv = spawn({ argv: [...prefix, '/bin/cat', file, link, other, ordinary] });
      const profile = argv[argv.indexOf('-p') + 1];
      assert.equal(argv[0], '/usr/bin/sandbox-exec');
      assert.equal(profile.includes('(deny file-write*)'), prefix.length > 0);
      assert.match(profile, /deny file-read-data/);
      assert.ok(!profile.includes('quoted'));
      if (process.platform === 'darwin') {
        const result = spawnSync(argv[0], argv.slice(1), { encoding: 'utf8' });
        assert.equal(result.status, 1, result.stderr);
        assert.equal(result.stdout, 'public');
        assert.match(result.stderr, /Operation not permitted|Permission denied/);
      }
    }
  }
});

test('only the approved call may read one outside path, including after an await', async t => {
  const { fs, methods, file, link, ordinary, other, call, gate, run, prompts } = fixture(t);
  const local = call(ordinary);
  assert.equal((await gate(local)).kind, 'allow');
  assert.equal((await gate(call(file))).kind, 'deny');
  assert.equal((await gate(call(link))).kind, 'deny');
  assert.equal((await gate(call(other), 'cancel')).kind, 'cancel');
  assert.equal((await gate(call(other), 'unknown')).kind, 'deny');
  const alias = ordinary + '-outside';
  if (!fileLink(t, other, alias)) return;
  assert.equal((await gate(call(alias))).kind, 'deny');
  assert.equal(prompts.length, 0);
  const outside = call(other);
  assert.equal((await gate(outside)).kind, 'allow');
  assert.equal(prompts.length, 1);
  assert.equal(prompts[0].reason, 'voxt-outside-read');
  await Promise.all([
    run(outside, async () => {
      await Promise.resolve();
      assert.equal(fs.readText({ path: other }), 'outside');
      assert.throws(() => fs.stat({ path: dirname(other) }), /outside/);
    }),
    run(local, async () => {
      assert.equal(fs.readBytes({ path: ordinary }), 'public');
      for (const name of methods) assert.throws(() => fs[name]({ path: other }), /outside/);
      assert.throws(() => fs.lstat(other), /outside/);
    }),
  ]);
  assert.throws(() => run(outside, () => fs.readText({ path: other })), /outside/);
});

test('a change of target during approval does not redirect the grant', async t => {
  const { fs, other, call, gate, run } = fixture(t);
  const target = other + '-new';
  writeFileSync(target, 'different');
  const exec = call(other);
  assert.equal((await gate(exec)).kind, 'allow');
  unlinkSync(other);
  if (!fileLink(t, target, other)) return;
  assert.throws(() => run(exec, () => fs.readText({ path: other })), /outside/);
});

test('a cancelled read releases the turn even if the approval channel never replies', async t => {
  const controller = new AbortController();
  const { call, gate, other } = fixture(t, () => {
    controller.abort();
    return new Promise(() => {});
  });
  assert.equal((await gate({ ...call(other), signal: controller.signal })).kind, 'cancel');
});

test('data volume aliases and moving an outside source never grant a read', t => {
  const { fs, file, other, ordinary } = fixture(t);
  if (process.platform === 'darwin') assert.throws(() => fs.readText({ path: '/System/Volumes/Data' + file }), /Private files/); // the Mac's data volume
  assert.throws(() => fs.moveFile({ path: other }, { path: ordinary }), /outside/);
});

test('commands can use temporary files and Git without reading personal data', { skip: process.platform !== 'darwin' }, t => {
  const { subprocess, ordinary, other } = fixture(t);
  const cwd = dirname(ordinary);
  const run = command => {
    const argv = subprocess.spawn({ argv: ['/bin/sh', '-c', command, 'fixture', other] });
    return spawnSync(argv[0], argv.slice(1), { cwd, env: { PATH: '/usr/bin:/bin', HOME: dirname(cwd) }, encoding: 'utf8' });
  };
  writeFileSync(join(dirname(cwd), '.gitconfig'), 'invalid fixture');
  const result = run('set -e; f=$(mktemp); echo ok > "$f"; cat "$f"; git init -q; git status --short >/dev/null');
  assert.equal(result.status, 0, result.stderr);
  assert.equal(result.stdout, 'ok\n');
  // Winter and summer, so that the rule is checked and not only today's offset.
  const dates = 'date -r 1767268800 "+%F %T %z"; date -r 1782907200 "+%F %T %z"';
  const outside = spawnSync('/bin/sh', ['-c', dates], { env: { PATH: '/usr/bin:/bin' }, encoding: 'utf8' });
  assert.equal(run(dates).stdout, outside.stdout);
  assert.equal(run('TZ=Asia/Tokyo date -r 1767268800 +%z').stdout, '+0900\n');
  assert.notEqual(run('mv "$1" ./moved').status, 0);
  assert.equal(readFileSync(other, 'utf8'), 'outside');
});

test('approved home tools grant one executable for one call', { skip: process.platform !== 'darwin' }, async t => {
  const previous = process.env.HOME;
  const home = mkdtempSync(join(realpathSync(tmpdir()), 'task-home-'));
  t.after(() => rmSync(home, { recursive: true, force: true }));
  let f;
  try {
    process.env.HOME = home;
    f = fixture(t);
  } finally {
    if (previous === undefined) delete process.env.HOME;
    else process.env.HOME = previous;
  }
  const { call, gate, run, prompts, subprocess } = f;
  const exec = command => ({ ...call(''), name: 'bash', arguments: { command } });
  for (const dir of ['bin', '.local/bin', '.cargo/bin', 'go/bin', '.nvm/versions/node/v22.1.0/bin', '.pyenv/versions/3.12.1/bin']) {
    const tool = join(home, dir, 'check');
    mkdirSync(dirname(tool), { recursive: true });
    writeFileSync(tool, '#!/bin/sh\necho ready\ncat "$0.sibling"\n', { mode: 0o700 });
    writeFileSync(tool + '.sibling', 'secret');
    const task = exec(tool);
    assert.equal((await gate(task)).kind, 'allow');
    assert.equal(prompts.pop()?.reason, 'voxt-home-tool');
    const launch = () => subprocess.spawn({ argv: [tool] });
    const argv = await run(task, launch);
    assert.ok(argv.includes('VOXT_TOOL=' + tool));
    const result = spawnSync(argv[0], argv.slice(1), { encoding: 'utf8' });
    assert.equal(result.stdout, 'ready\n', result.stderr);
    assert.notEqual(result.status, 0);
    assert.ok(!(await run(task, launch)).includes('VOXT_TOOL=' + tool));
    symlinkSync(tool, tool + '-link');
    await gate(exec(tool + '-link'));
    await gate(exec(tool + ' && echo other'));
    assert.equal(prompts.length, 0);
    const changed = exec(tool);
    await gate(changed);
    assert.equal(prompts.pop()?.reason, 'voxt-home-tool');
    writeFileSync(tool, 'changed');
    assert.throws(() => run(changed, launch), /changed/);
  }
});

test('a call may see whether a parent folder has .git, and nothing else outside the task folder', async t => {
  const { fs, methods, file, other, ordinary, call, run } = fixture(t);
  const parent = dirname(other);
  const marker = join(parent, '.git');
  writeFileSync(marker, 'gitdir: elsewhere');
  mkdirSync(join(parent, 'sibling'));
  writeFileSync(join(parent, 'sibling', '.git'), 'gitdir: elsewhere');
  await run(call(ordinary), async () => {
    await Promise.resolve();
    // The fixture's stat returns the content. Only stat may reach the entry, in each parent up to the root.
    assert.equal(fs.stat({ path: marker }), 'gitdir: elsewhere');
    assert.throws(() => fs.stat({ path: join(dirname(parent), '.git') }), { code: 'ENOENT' });
    assert.throws(() => fs.stat({ path: '/.git' }), { code: 'ENOENT' });
    for (const name of methods) {
      if (name !== 'stat') assert.throws(() => fs[name]({ path: marker }), /outside/);
      for (const path of [other, parent, join(parent, 'AGENTS.md'), join(marker, 'config'), join(parent, 'sibling', '.git')]) {
        assert.throws(() => fs[name]({ path }), /outside/);
      }
    }
    assert.throws(() => fs.lstat(marker), /outside/);
    assert.throws(() => fs.stat({ path: join(dirname(file), '.git') }), /Private files/);
    unlinkSync(marker);
    if (!fileLink(t, other, marker)) return;
    assert.throws(() => fs.stat({ path: marker }), /outside/);
  });
});

test('Windows commands start only through Voxt task-command, with the runner\'s arguments', { skip: process.platform !== 'win32' }, async t => {
  const { call, gate, subprocess, prompts, run } = fixture(t);
  const sandboxed = ['C:\\node.exe', 'C:\\dsh\\runner.js', '--workspace', 'C:\\task', '--mode', 'workspace-write', '--', 'pwsh.exe', '-Command', 'Get-ChildItem'];
  assert.deepEqual(await run(call(''), () => subprocess.spawn({ argv: sandboxed })), [
    runner.voxt, 'task-command', '--private', runner.list, '--drive', runner.drive,
    '--workspace', 'C:\\task', '--mode', 'workspace-write', '--', 'pwsh.exe', '-Command', 'Get-ChildItem',
  ]);
  // A command without DeepSeek's runner has no sandbox, and never starts.
  assert.throws(() => subprocess.spawn({ argv: ['pwsh.exe', '-Command', 'Get-ChildItem'] }), /only inside the task sandbox/);
  assert.throws(() => subprocess.spawn({ argv: sandboxed.filter(arg => arg !== '--') }), /only inside the task sandbox/);
  assert.throws(() => subprocess.spawnTerminal({ argv: sandboxed }), /Terminals are unavailable/);
  assert.throws(() => commandArgv(sandboxed, { ...runner, drive: '' }), /No drive letter/);
  // A command the model asks to run without the sandbox is refused before the SDK asks the user.
  const exec = { ...call(''), name: 'pwsh', arguments: { command: 'Get-Content C:\\Users\\me\\.ssh\\id_rsa', sandbox_permissions: 'danger-full-access' } };
  assert.equal((await gate(exec, 'ask')).kind, 'deny');
  assert.equal((await gate({ ...exec, arguments: { command: 'Get-ChildItem' } })).kind, 'allow');
  assert.equal(prompts.length, 0);
  assert.throws(() => protect({ fs: {}, subprocess }, ['C:\\private'], '.', '.'), /Invalid Windows task configuration/);
});
