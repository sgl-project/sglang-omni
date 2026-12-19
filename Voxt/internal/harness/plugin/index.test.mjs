import assert from 'node:assert/strict';
import test from 'node:test';
import { once } from 'node:events';
import { mkdtempSync, rmdirSync } from 'node:fs';
import { createConnection } from 'node:net';
import { apply, requiresApproval } from './index.mjs';

test('command and unfamiliar tools require a screen decision even in the workspace', () => {
  for (const name of ['bash', 'pwsh', 'terminal_send', 'run_code', 'unknown']) {
    assert.ok(requiresApproval({ name, arguments: { command: 'echo ok' } }), name);
  }
  for (const name of ['read', 'write', 'edit', 'ask_user_question', 'todo_write']) {
    assert.equal(requiresApproval({ name }), false, name);
  }
});

test('a patch can remove a file via Delete File or Move to, even after an addition', () => {
  const asks = (input) => requiresApproval({ name: 'apply_patch', arguments: { input } });
  const add = '*** Begin Patch\n*** Add File: a\n+*** Delete File: sample text\n';
  assert.equal(asks(add + '*** End Patch'), false);
  assert.ok(asks(add + '  *** Delete File: b\r\n*** End Patch'));
  assert.ok(asks('*** Begin Patch\n*** Update File: b\n*** Move to: c\n*** End Patch'));
  assert.ok(asks(undefined));
});

test('refusal blocks retries through other tools until the next user request', async t => {
  const hooks = new Map();
  const folder = mkdtempSync('/tmp/voxt-');
  const path = folder + '/s';
  const previous = process.env.DSH_PERMISSION_MODE;
  try {
    process.env.DSH_PERMISSION_MODE = 'workspace-write';
    apply({
      on: (key, hook) => hooks.set(key, hook),
      fs: { processPath: x => x },
      effect: setup => t.after(setup()),
    }, { socket: path });
  } finally {
    if (previous === undefined) delete process.env.DSH_PERMISSION_MODE;
    else process.env.DSH_PERMISSION_MODE = previous;
  }
  t.after(() => rmdirSync(folder));
  const send = async method => {
    const socket = createConnection(path);
    try {
      socket.write(JSON.stringify({ method }) + '\n');
      const [reply] = await once(socket, 'data');
      assert.ok(JSON.parse(reply).ok);
    } finally {
      socket.destroy();
    }
  };
  const policy = name => hooks.get('tools/pre-execute')({ name }, () => ({ kind: 'allow' }));
  const write = file => hooks.get('fs/write-intent')(file, { name: 'apply_patch' }, () => ({ kind: 'createIfAbsent' }));
  assert.equal((await policy('bash')).kind, 'allow');
  await send('review-turn');
  await assert.rejects(write('../outside'), /task folder/);
  await send('declined');
  for (const name of ['write', 'edit', 'bash', 'apply_patch', 'unknown']) {
    assert.equal((await policy(name)).kind, 'deny', name);
  }
  await assert.rejects(write('notes'), /declined/);
  assert.equal((await policy('read')).kind, 'allow');
  await send('review-turn');
  assert.equal((await policy('write')).kind, 'allow');
  assert.equal((await policy('bash')).kind, 'ask');
});
