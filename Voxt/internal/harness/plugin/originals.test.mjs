import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { appendFileSync, chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, realpathSync, renameSync, rmSync, symlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import test from 'node:test';
import { originals, recover } from './originals.mjs';

function folder(t, files) {
  const top = realpathSync(mkdtempSync(join(tmpdir(), 'originals-test-')));
  t.after(() => rmSync(top, { recursive: true, force: true }));
  const dir = join(top, 'work'), home = join(top, 'home');
  const at = name => join(dir, name);
  mkdirSync(dir);
  for (const [name, text] of Object.entries(files)) {
    mkdirSync(dirname(at(name)), { recursive: true });
    writeFileSync(at(name), text);
  }
  // Each original as [path without the date, text].
  const trash = () => existsSync(at('.trash')) ? readdirSync(at('.trash'), { recursive: true, withFileTypes: true })
    .filter(one => one.isFile()).map(one => join(one.parentPath, one.name).replaceAll('\\', '/'))
    .map(path => [path.split('/.trash/')[1].replace(/^[^/]*\//, ''), readFileSync(path, 'utf8')]).sort() : []; // Windows paths too
  const open = options => originals(dir, home, options);
  return { dir, home, at, trash, open };
}

test('a command that changes, empties or deletes files leaves their originals', t => {
  const { at, trash, open, home } = folder(t, { 'a.txt': 'a', 'sub/b.txt': 'b', 'c.txt': 'c', 'd.txt': 'd' });
  const kept = open();
  assert.equal(kept.folder(), undefined);
  writeFileSync(at('a.txt'), '');
  rmSync(at('sub'), { recursive: true });
  writeFileSync(at('new.txt'), 'new');
  kept.after();
  const now = new Date();
  assert.match(readdirSync(at('.trash'))[0], new RegExp(`^${now.getFullYear()}-\\d\\d-${String(now.getDate()).padStart(2, '0')} ${String(now.getHours()).padStart(2, '0')}-`)); // the user's clock
  const first = [['a.txt', 'a'], ['sub/b.txt', 'b']];
  assert.deepEqual(trash(), first);
  // What the task made or changed itself is no original.
  kept.folder();
  kept.file(at('a.txt'));
  appendFileSync(at('a.txt'), 'more');
  writeFileSync(at('new.txt'), 'newer');
  kept.after();
  assert.deepEqual(trash(), first);
  // A command that also changes the copies in .trash does not spoil them.
  for (const one of readdirSync(at('.trash'))) writeFileSync(join(at('.trash'), one, 'a.txt'), 'spoiled');
  kept.after();
  assert.deepEqual(trash(), first);
  // The user saved the file between two commands.
  writeFileSync(at('a.txt'), 'mine');
  kept.folder();
  writeFileSync(at('a.txt'), 'overwritten');
  kept.after();
  assert.deepEqual(trash(), [['a.txt', 'a'], ['a.txt', 'mine'], ['sub/b.txt', 'b']]);
  kept.end();
  kept.file(at('c.txt'));
  writeFileSync(at('c.txt'), 'C');
  kept.end();
  assert.deepEqual(trash().filter(([name]) => name === 'c.txt'), [['c.txt', 'c']]);
  assert.deepEqual(readdirSync(home).filter(name => !name.startsWith('old-')), []);
});

test('moved and unchanged files need no copy, a replaced one does', t => {
  const { at, trash, open } = folder(t, { 'a.txt': 'a', 'b.txt': 'b', 'c.txt': 'c' });
  const kept = open();
  kept.folder();
  mkdirSync(at('.trash/mine'), { recursive: true });
  renameSync(at('a.txt'), at('.trash/mine/a.txt'));
  renameSync(at('b.txt'), at('c.txt'));
  kept.after();
  kept.after();
  assert.deepEqual(trash(), [['a.txt', 'a'], ['c.txt', 'c']]);
});

test('an unreadable item does not stop a command, and too many files are reported', t => {
  const { at, trash, open } = folder(t, { 'a.txt': 'a', 'b.txt': 'b', 'deep/c.txt': 'c', 'locked/x': 'x', 'node_modules/x.js': 'x' });
  chmodSync(at('b.txt'), 0);
  chmodSync(at('locked'), 0);
  const missing = open().folder();
  chmodSync(at('locked'), 0o700);
  assert.equal(missing, undefined);
  const kept = open({ entries: 2 });
  assert.equal(kept.folder()?.replaceAll('\\', '/'), 'deep/c.txt');
  // The others are still kept.
  writeFileSync(at('a.txt'), 'A');
  kept.after();
  assert.deepEqual(trash(), [['a.txt', 'a']]);
});

test('links are not followed, and a failure is reported without an error', t => {
  const { at, open } = folder(t, { 'a.txt': 'a' });
  const other = folder(t, { 'secret.txt': 'secret' });
  symlinkSync(other.dir, at('link'), 'junction'); // a link Windows users can make
  symlinkSync(other.dir, at('.trash'), 'junction');
  const kept = open();
  assert.throws(() => kept.file(at('link/secret.txt')), /link/);
  kept.folder();
  writeFileSync(at('a.txt'), 'A');
  kept.after();
  assert.equal(kept.failed, 'a.txt');
  assert.deepEqual(readdirSync(other.dir), ['secret.txt']);
  // It can still be saved when the cause is gone.
  rmSync(at('.trash'));
  kept.after();
  assert.equal(kept.failed, undefined);
});

test('the next start saves the originals of a process that was killed', t => {
  const { dir, home, at, trash } = folder(t, { 'a.txt': 'a', 'b.txt': 'b' });
  const code = `import { originals } from ${JSON.stringify(import.meta.resolve('./originals.mjs'))};
    import { writeFileSync } from 'node:fs';
    originals(${JSON.stringify(dir)}, ${JSON.stringify(home)}).folder();
    writeFileSync(${JSON.stringify(at('a.txt'))}, 'A');
    process.kill(process.pid, 'SIGKILL');`;
  const killed = spawnSync(process.execPath, ['--input-type=module', '-e', code]);
  if (process.platform === 'win32') assert.notEqual(killed.status, 0); // Windows has no signals: it ends with a status
  else assert.equal(killed.signal, 'SIGKILL');
  assert.deepEqual(trash(), []);
  recover(home);
  assert.deepEqual(trash(), [['a.txt', 'a']]);
  recover(home);
  assert.deepEqual(trash(), [['a.txt', 'a']]);
});
