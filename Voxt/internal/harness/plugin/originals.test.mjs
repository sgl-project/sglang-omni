import assert from 'node:assert/strict';
import { appendFileSync, existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, realpathSync, renameSync, rmSync, symlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { originals } from './originals.mjs';

function folder(t, files) {
  const dir = realpathSync(mkdtempSync(join(tmpdir(), 'originals-test-')));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  for (const [name, text] of Object.entries(files)) {
    mkdirSync(join(dir, name, '..'), { recursive: true });
    writeFileSync(join(dir, name), text);
  }
  const at = name => join(dir, name);
  const trash = () => existsSync(at('.trash')) ? Object.fromEntries(readdirSync(at('.trash'), { recursive: true, withFileTypes: true })
    .filter(one => one.isFile()).map(one => [join(one.parentPath, one.name).split('/.trash/')[1].replace(/^[^/]*\//, ''), readFileSync(join(one.parentPath, one.name), 'utf8')])) : {};
  return { dir, at, trash };
}

test('a command that changes, empties or deletes files leaves their originals', t => {
  const { dir, at, trash } = folder(t, { 'a.txt': 'a', 'sub/b.txt': 'b', 'c.txt': 'c', 'd.txt': 'd' });
  const kept = originals(dir);
  assert.equal(kept.folder(), true);
  writeFileSync(at('a.txt'), '');
  rmSync(at('sub'), { recursive: true });
  writeFileSync(at('new.txt'), 'new');
  kept.save();
  assert.deepEqual(trash(), { 'a.txt': 'a', 'sub/b.txt': 'b' });
  // Later changes in the turn do not replace the first original.
  kept.folder();
  kept.file(at('a.txt'));
  appendFileSync(at('a.txt'), 'more');
  writeFileSync(at('new.txt'), 'newer');
  kept.save();
  assert.deepEqual(trash(), { 'a.txt': 'a', 'sub/b.txt': 'b' });
  // Nor does a command that also changes the copies in .trash.
  for (const one of readdirSync(at('.trash'))) writeFileSync(join(at('.trash'), one, 'a.txt'), 'spoiled');
  kept.save();
  assert.equal(trash()['a.txt'], 'a');
  kept.turn();
  kept.file(at('c.txt'));
  writeFileSync(at('c.txt'), 'C');
  kept.save();
  assert.equal(trash()['c.txt'], 'c');
});

test('moved and unchanged files need no copy, a replaced one does', t => {
  const { dir, at, trash } = folder(t, { 'a.txt': 'a', 'b.txt': 'b', 'c.txt': 'c' });
  const kept = originals(dir);
  kept.folder();
  mkdirSync(at('.trash'));
  renameSync(at('a.txt'), at('.trash/a.txt'));
  renameSync(at('b.txt'), at('c.txt'));
  kept.save();
  assert.deepEqual(Object.keys(trash()).sort(), ['a.txt', 'c.txt']);
  assert.equal(trash()['c.txt'], 'c');
});

test('a large folder is reported and links are not followed', t => {
  const { dir, at } = folder(t, { 'a.txt': 'a', 'b.txt': 'b', 'node_modules/x.js': 'x' });
  const other = folder(t, { 'secret.txt': 'secret' });
  assert.equal(originals(dir, { entries: 1 }).folder(), false);
  assert.equal(originals(dir, { bytes: 1 }).folder(), false);
  assert.equal(originals(dir, { entries: 2 }).folder(), true);
  symlinkSync(other.dir, at('link'));
  symlinkSync(other.dir, at('.trash'));
  const kept = originals(dir);
  kept.folder();
  assert.throws(() => kept.file(at('link/secret.txt')) ?? (writeFileSync(at('a.txt'), 'A'), kept.save()), /link/);
  assert.throws(() => originals(dir).file(at('link/secret.txt')), /link/);
  assert.deepEqual(readdirSync(other.dir), ['secret.txt']);
});
