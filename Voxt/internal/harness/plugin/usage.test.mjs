import assert from 'node:assert/strict';
import { test } from 'node:test';
import { guardUsage } from './index.mjs';

// Exercise the SDK hooks in their real order: response, pre-execute,
// optional permission checks, final guard, and only then tool dispatch.
function fixture() {
  const hooks = {};
  let guard;
  const reset = guardUsage({
    on(name, handler) { hooks[name] = handler; },
    inject(names, activate) {
      assert.deepEqual(names, ['tools']);
      activate({ tools: { guard: fn => { guard = fn; } } });
    },
  });
  const allow = async () => ({ kind: 'allow' });
  return {
    reset,
    guard: () => guard(),
    check: (next = allow) => hooks['tools/pre-execute']({}, next),
    stream: (next, extra) => hooks['llm/stream']({ sessionId: 'root', ...extra }, next),
  };
}

async function finish(f, counts, kind = 'tool-calls', options) {
  const stream = f.stream(async function* () {
    for (const totalTokens of counts) yield { type: 'usage', usage: { totalTokens } };
    yield { type: 'finish', reason: { kind } };
  }, options);
  for await (const chunk of stream) {
    if (chunk.type === 'finish') return chunk.reason.kind;
  }
  assert.fail('missing terminal chunk');
}

test('reserve blocks the tool and the next request before the host sees the finish', async () => {
  const f = fixture();
  await finish(f, [12000, 21000]);
  assert.equal((await f.check()).kind, 'allow');
  const chunks = f.stream(async function* () {
    yield { type: 'usage', usage: { totalTokens: 41000 } };
    yield { type: 'finish', reason: { kind: 'tool-calls' } };
  }, { sessionId: 'child' });
  for await (const chunk of chunks) {
    if (chunk.type !== 'finish') continue;
    assert.equal((await f.check(() => assert.fail('reached approval'))).kind, 'cancel');
    assert.ok(f.guard());
    const blocked = f.stream(() => assert.fail('dispatched another request'));
    assert.equal((await blocked.next()).value.reason.kind, 'aborted');
  }
  f.reset();
  assert.equal(f.guard(), undefined);
  assert.equal(await finish(f, [150]), 'tool-calls');
  assert.equal((await f.check()).kind, 'allow');
});

test('latest usage replaces estimates and a response without tools needs no reserve', async () => {
  const f = fixture();
  await finish(f, [85000, 50000]);
  assert.equal(f.guard(), undefined);
  await finish(f, [49999], 'stop');
  assert.equal(f.guard(), undefined);
  await finish(f, [1], 'stop');
  assert.ok(f.guard());
});

test('ignore auxiliary requests and stop the 25th unmetered tool before execution', async () => {
  const f = fixture();
  await finish(f, [120000], 'stop', { purpose: 'title' });
  for (let i = 0; i < 24; i++) await finish(f, []);
  assert.equal((await f.check()).kind, 'allow');
  await finish(f, [0]);
  assert.equal((await f.check()).kind, 'cancel');
});

test('preserve denials and recheck when another operation spends the budget', async () => {
  const f = fixture();
  const refusal = { kind: 'deny', reason: 'outside folder' };
  assert.equal(await f.check(async () => refusal), refusal);
  const paused = await f.check(async () => {
    await finish(f, [100000]);
    return { kind: 'allow' };
  });
  assert.equal(paused.kind, 'cancel');
  assert.ok(f.guard());
});
