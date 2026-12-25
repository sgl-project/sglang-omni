import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, symlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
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
  const fs = { processPath: path => path };
  const methods = ['readText', 'readBytes', 'readByteRange', 'streamText', 'listDir', 'stat', 'lstat'];
  for (const method of methods) fs[method] = path => readFileSync(path, 'utf8');
  const subprocess = { spawn: options => options.argv, spawnTerminal: options => options.argv };
  protect({ fs, subprocess }, [root]);
  return { fs, methods, subprocess, file, link, ordinary };
}

test('private file checks cover aliases and respect directory boundaries', t => {
  const { fs, methods, file, link, ordinary } = fixture(t);
  for (const method of methods) {
    for (const path of [file, link, file.toUpperCase()]) {
      assert.throws(() => fs[method](path), /Private files/);
    }
    assert.equal(fs[method](ordinary), 'public');
  }
  assert.throws(() => protect({}, []), /Missing private/);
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
