import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, symlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import test from 'node:test';
import { protect } from './index.mjs';

function fixture(t) {
  const dir = mkdtempSync(join(realpathSync(tmpdir()), 'task-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const root = join(dir, 'private (test) "quoted"');
  const file = join(root, 'sample');
  const link = join(dir, 'link');
  const ordinary = root + '-project';
  mkdirSync(root);
  writeFileSync(file, 'private');
  writeFileSync(ordinary, 'public');
  symlinkSync(file, link);
  const fs = {
    processPath: target => target.path,
    lstat: (path, opts) => resolve(opts?.cwd ?? '.', path),
  };
  const methods = ['readText', 'readBytes', 'readByteRange', 'streamText', 'listDir', 'stat'];
  for (const method of methods) fs[method] = target => readFileSync(target.path, 'utf8');
  for (const name of ['writeText', 'writeBytes', 'patchText', 'editText', 'deleteFile', 'moveFile']) {
    fs[name] = () => 'allowed';
  }
  const subprocess = { spawn: options => options.argv, spawnTerminal: options => options.argv };
  protect({ fs, subprocess }, [root]);
  return { fs, methods, subprocess, file, link, ordinary };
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
  symlinkSync(dirname(file), alias);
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

test('commands keep the workspace policy and receive the same private roots in both modes', t => {
  const { subprocess, file, link, ordinary } = fixture(t);
  const policy = '(version 1) (allow default) (deny file-write*)';
  for (const spawn of [subprocess.spawn, subprocess.spawnTerminal]) {
    assert.throws(() => spawn({ argv: ['sandbox-exec', '-f', 'unknown'] }), /Unrecognized/);
    for (const prefix of [[], ['sandbox-exec', '-p', policy]]) {
      const argv = spawn({ argv: [...prefix, '/bin/cat', file, link, ordinary] });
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
