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

test('reported usage never blocks a tool or the next request', async () => {
  const f = fixture();
  for (const tokens of [52000, 100000, 120000]) {
    assert.equal(await finish(f, [tokens]), 'tool-calls');
    assert.equal((await f.check()).kind, 'allow');
    assert.equal(f.guard(), undefined);
  }
});

test('ignore auxiliary requests and stop the 25th unmetered tool before execution', async () => {
  const f = fixture();
  await finish(f, [], 'stop', { purpose: 'title' });
  for (let i = 0; i < 24; i++) await finish(f, []);
  assert.equal((await f.check()).kind, 'allow');
  await finish(f, [0]);
  assert.equal((await f.check()).kind, 'cancel');
  const blocked = f.stream(() => assert.fail('dispatched another request'));
  assert.equal((await blocked.next()).value.reason.kind, 'aborted');
  f.reset();
  assert.equal(f.guard(), undefined);
});

test('preserve denials and recheck when another operation hits the unmetered limit', async () => {
  const f = fixture();
  const refusal = { kind: 'deny', reason: 'outside folder' };
  assert.equal(await f.check(async () => refusal), refusal);
  const paused = await f.check(async () => {
    for (let i = 0; i < 25; i++) await finish(f, [], 'tool-calls', { sessionId: 'child' });
    return { kind: 'allow' };
  });
  assert.equal(paused.kind, 'cancel');
  assert.ok(f.guard());
});
