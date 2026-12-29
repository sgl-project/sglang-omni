import assert from 'node:assert/strict';
import test from 'node:test';
import { guard } from './index.mjs';

test('a patch backs up each changed source once and never overwrites an Add or Move destination', async () => {
  const hooks = new Map();
  const files = new Map([['old', 1], ['new', 3], ['deleted', 2]]);
  const copies = [];
  guard({
    on: (key, hook) => hooks.set(key, hook),
    fs: { processPath: x => x, stat: path => ({ type: 'file', version: files.get(path) }) },
  }, async file => copies.push(file), () => true);
  const call = { name: 'apply_patch' };
  const run = (op, path) => hooks.get('fs/' + op + '-intent')(path, call, () => undefined);
  for (const phase of ['preflight', 'commit']) {
    assert.deepEqual(await run('delete', 'deleted'), { version: 2 }, phase);
    assert.deepEqual(await run('edit', 'old'), { version: 1 }, phase);
    assert.deepEqual(await run('write', 'new'), { kind: 'createIfAbsent' }, phase);
  }
  assert.deepEqual(copies, ['deleted', 'old']);
  files.set('old', 4);
  await run('edit', 'old');
  assert.deepEqual(copies, ['deleted', 'old', 'old']);
});
