import assert from 'node:assert/strict';
import { test } from 'node:test';
import { createHash } from 'node:crypto';
import { promptHistory } from './index.mjs';

// A step of 1 shortens at once, so these can use small fixtures.
const { project: compactReads } = promptHistory(1);

const doc = 'Read fixture. '.repeat(100);
function read(id, text = doc, args = { file_path: '/work/doc' }, name = 'read') {
  return [
    { role: 'assistant', content: [{ type: 'tool-call', name, id, arguments: JSON.stringify(args) }] },
    { role: 'tool', toolCallId: id, content: [{ type: 'text', text }], isError: false },
  ];
}

function page(id, text) {
  const controls = Array.from({ length: 40 }, (_, i) => [String(i), 'BUTTON', 'button ' + i]);
  const data = { text, controls, videos: [{ paused: true }], truncated: true };
  return read(id, JSON.stringify(data), { action: 'read', url: 'https://example.org' }, 'voxt_browser');
}

test('project repeated results only into this request, keeping call pairs and recent comparisons', () => {
  const messages = [
    { role: 'user', content: [{ type: 'text', text: doc }] },
    ...read('a'), ...read('b', doc + 'amended'), ...read('c'), ...read('d'),
  ];
  const request = Object.freeze({ sessionId: 'root', messages: Object.freeze(messages) });
  const original = structuredClone(request);
  const result = compactReads(request);
  assert.deepEqual(request, original);
  assert.ok(Object.isFrozen(result.messages[2].content[0]));
  assert.equal(result.messages[2].toolCallId, 'a');
  assert.match(result.messages[2].content[0].text, /Identical read omitted/);
  assert.equal(result.messages.length, messages.length);
  messages.forEach((msg, i) => { if (i !== 2) assert.equal(result.messages[i], msg); });
  assert.equal(compactReads({ ...request, purpose: 'summary' }).messages, messages);
});

test('older snapshots retain labels, text and status, with two live page reads intact', () => {
  const messages = [
    ...page('a', '12 unread'), ...page('b', '9 unread'), ...page('c', '4 unread'),
    ...read('file1'), ...read('file2'),
  ];
  const result = compactReads({ messages, sessionId: 'root' });
  const text = result.messages[1].content[0].text;
  const old = JSON.parse(text);
  assert.ok(text.length < messages[1].content[0].text.length);
  assert.equal(old.text, '12 unread');
  assert.equal(old.truncated, true);
  assert.deepEqual(old.videos, [{ paused: true }]);
  assert.deepEqual(old.oldLabels.at(-1), 'button 39');
  assert.equal(result.messages[3], messages[3]);
  assert.equal(result.messages[5], messages[5]);
});

test('the parts of one page read count as one page', () => {
  const part = (id, n, url = 'https://example.org/long') => read(id, JSON.stringify({
    text: doc + n, part: n, parts: 3, links: [['Next', url + '/next']], controls: [['2', 'tab', 'Tab']],
  }), { action: 'read', url, ...(n > 1 ? { part: String(n) } : {}) }, 'voxt_browser');
  const messages = [...part('old', 1, 'https://example.org/old'), ...part('one', 1), ...part('two', 2), ...part('three', 3), ...part('new', 1, 'https://example.org/new')];
  const result = compactReads({ messages, sessionId: 'root' });
  assert.deepEqual(result.messages.slice(2), messages.slice(2));
  assert.deepEqual(JSON.parse(result.messages[1].content[0].text).oldLabels, ['Tab', 'Next']);
});

test('keep other files, writes, errors, mixed media, unmatched calls and tiny results intact', () => {
  const failed = read('denied');
  failed[1].isError = true;
  const mixed = read('media');
  mixed[1].content.push({ type: 'image' });
  const messages = [
    ...read('other', doc, { file_path: '/other' }),
    ...read('mutate', doc, { file_path: '/work/doc' }, 'write'),
    ...read('tiny', 'ok'), ...read('short', 'ok'), ...failed, ...mixed, read('unknown')[1],
    ...read('x'), ...read('y'),
  ];
  const request = { messages, sessionId: 'root' };
  assert.equal(compactReads(request), request);
});

test('remove only attested host suffixes, including superseded instructions, from previous turns of this session', () => {
  const history = promptHistory();
  const suffix = '\n\nHost formatting rules. 备份开启。';
  const user = (id, text) => ({ role: 'user', source: { kind: 'user' }, id, content: [{ type: 'text', text }] });
  const submit = (messages, tail) => {
    const text = messages.at(-1).content[0].text;
    const digest = createHash('sha256').update(text).digest('hex');
    history.begin('main', { digest, suffixBytes: Buffer.byteLength(tail) });
    return history.project({ sessionId: 'main', messages });
  };
  const first = user('one', '我引用了这段文字' + suffix + suffix);
  assert.equal(submit([first], suffix).messages[0], first);
  // Unchanged instructions stay, so that the provider's cache still matches.
  const again = [first, user('again', '继续' + suffix)];
  assert.deepEqual(submit(again, suffix).messages, again);
  const other = user('two', '换个设置\n\n备份关闭。');
  submit([first, other], '\n\n备份关闭。');
  const quoted = user('three', 'quote' + suffix);
  const next = '\n\n新的说明。';
  const last = user('four', 'continue' + next);
  const messages = [first, other, quoted, last];
  const result = submit(messages, next);
  assert.equal(result.messages[0].content[0].text, '我引用了这段文字' + suffix);
  assert.equal(first.content[0].text, '我引用了这段文字' + suffix + suffix);
  assert.equal(result.messages[1].content[0].text, '换个设置');
  assert.deepEqual(result.messages.slice(2), messages.slice(2));
  const changed = user('one', 'changed' + suffix);
  assert.equal(submit([changed, last], next).messages[0], changed);
  assert.equal(history.project({ sessionId: 'child', messages }).messages, messages);
  history.begin('main', null);
  assert.equal(history.project({ sessionId: 'main', messages }).messages, messages);
});

test('limit earlier file and page results by UTF-8 bytes while keeping the current turn and transcript', () => {
  const followup = { role: 'user', source: { kind: 'user' }, content: [{ type: 'text', text: 'continue' }] };
  const failed = read('failed', 'error'.repeat(10000));
  failed[1].isError = true;
  const messages = [
    ...page('large', 'old page'.repeat(25000)),
    ...read('old', '旧'.repeat(10000)),
    ...page('recent', '新'.repeat(10000)),
    ...failed,
    ...read('write', doc, { file_path: '/work/doc' }, 'write'),
    followup,
    ...read('current', 'x'.repeat(200000)),
    ...page('live', 'y'.repeat(200000)),
  ];
  const request = Object.freeze({ messages: Object.freeze(messages), sessionId: 'root' });
  const original = structuredClone(request);
  const result = compactReads(request);
  assert.deepEqual(request, original);
  assert.equal(result.messages.length, messages.length);
  messages.forEach((msg, i) => {
    if (i === 1 || i === 3) {
      assert.equal(result.messages[i].toolCallId, msg.toolCallId);
      assert.match(result.messages[i].content[0].text, /Earlier read omitted/);
    } else {
      assert.equal(result.messages[i], msg);
    }
  });
  assert.equal(compactReads({ ...request, purpose: 'summary' }).messages, messages);
});

test('bound old command output but preserve replies without changing tool calls or current work', () => {
  const large = '文'.repeat(16385);
  const user = { role: 'user', source: { kind: 'user' }, content: [{ type: 'text', text: large }] };
  const reply = { role: 'assistant', content: [{ type: 'text', text: large }] };
  const command = id => read(id, large, { command: 'git log' }, 'bash');
  const failed = command('failed');
  failed[1].isError = true;
  const messages = [user, ...command('old'), reply, ...failed, user, ...command('live'), reply];
  const original = structuredClone(messages);
  const { messages: projected } = compactReads({ sessionId: 'root', messages });
  assert.deepEqual(messages, original);
  assert.match(projected[2].content[0].text, /command output omitted/);
  assert.equal(projected[2].toolCallId, 'old');
  assert.equal(projected[3], reply);
  messages.forEach((msg, i) => {
    if (i !== 2) assert.equal(projected[i], msg);
  });
});

test('app reads share the follow-up budget and only identical trees of the same app collapse', () => {
  const tree = (id, app, text = doc) => read(id, text, { app, action: 'read' }, 'voxt_computer');
  const messages = [
    ...tree('a', 'com.apple.Safari'), ...tree('b', 'org.mozilla.firefox'),
    ...tree('c', 'com.apple.Safari'), ...tree('d', 'com.apple.Safari', doc + 'changed'),
  ];
  const result = compactReads({ messages, sessionId: 'root' });
  assert.match(result.messages[1].content[0].text, /Identical read omitted/);
  assert.deepEqual(result.messages.slice(2), messages.slice(2));
  const followup = { role: 'user', source: { kind: 'user' }, content: [] };
  const large = tree('large', 'com.apple.Safari', doc.repeat(40));
  const next = compactReads({ messages: [...large, followup, ...messages], sessionId: 'root' });
  assert.match(next.messages[1].content[0].text, /Earlier read omitted/);
  assert.equal(next.messages.at(-1), messages.at(-1));
});

test('within a turn, shorten older reads only in large steps', () => {
  const { project } = promptHistory(40000);
  const user = { role: 'user', source: { kind: 'user' }, content: [{ type: 'text', text: 'go' }] };
  const long = i => page(String(i), i + 'x'.repeat(3000));
  const messages = [user];
  let changes = 0, sent = [];
  for (let i = 0; i < 40; i++) {
    messages.push(...long(i));
    const next = project({ sessionId: 'root', messages }).messages.map(m => JSON.stringify(m));
    if (sent.some((m, j) => m !== next[j])) changes++;
    sent = next;
  }
  const total = messages.reduce((sum, m) => sum + (m.role === 'tool' ? m.content[0].text.length : 0), 0);
  assert.equal(changes, Math.floor(total / 40000));
  assert.ok(sent.join('').length < messages.map(m => JSON.stringify(m)).join('').length);
});

test('a follow-up leaves completed turns alone until they hold a large step', () => {
  const user = { role: 'user', source: { kind: 'user' }, content: [{ type: 'text', text: 'go on' }] };
  const messages = [user, ...page('a', 'one'), ...page('b', 'two'), ...page('c', 'three'), user];
  const request = { sessionId: 'root', messages };
  assert.equal(promptHistory().project(request), request);
  assert.notEqual(promptHistory(1).project(request), request);
});

test('steering keeps active reads and does not restore old browser instructions', () => {
  const history = promptHistory(1);
  const user = (id, text) => ({ role: 'user', source: { kind: 'user' }, id, content: [{ type: 'text', text }] });
  const request = messages => history.project({ sessionId: 'main', messages });
  function begin(id, words, suffix) {
    const text = words + suffix;
    const digest = createHash('sha256').update(text).digest('hex');
    history.begin('main', { digest, suffixBytes: Buffer.byteLength(suffix) });
    return user(id, text);
  }
  const first = begin('one', 'Read Safari', '\n\nUse only Safari');
  request([first]);
  const second = begin('two', 'Read report', '\n\nUse only Firefox');
  const messages = [first, second, ...read('report', '文'.repeat(16385))];
  request(messages);
  const steer = user('three', 'Also give me a summary');
  const active = request([...messages, steer]).messages;
  assert.equal(active[0].content[0].text, 'Read Safari');
  assert.deepEqual(active.slice(1), [...messages.slice(1), steer]);
  // An identical request starts a new turn. Its predecessor may still
  // be the last visible host message while the SDK appends the new one.
  const next = begin('four', 'Read report', '\n\nUse only Firefox');
  const pending = request([...messages, steer]).messages;
  assert.equal(pending[0], first);
  assert.match(pending[3].content[0].text.slice(0, 64), /Earlier read omitted/);
  const done = request([...messages, steer, next]).messages;
  assert.match(done[3].content[0].text.slice(0, 64), /Earlier read omitted/);
  assert.equal(done[4], steer);
  assert.equal(done[1], second, 'the same instructions stay');
  assert.equal(done[5], next);
});

test('charge prior reads after deduplication and include short multilingual results', () => {
  const next = { role: 'user', source: { kind: 'user' }, content: [{ type: 'text', text: 'compare' }] };
  const earlier = read('earlier', 'a'.repeat(12000));
  const repeated = 'x'.repeat(15000);
  const messages = [...earlier, ...read('b', repeated), ...read('c', repeated), ...read('d', repeated), next];
  const result = compactReads({ sessionId: 'root', messages });
  assert.equal(result.messages[1], earlier[1]);
  assert.match(result.messages[3].content[0].text, /Identical read omitted/);

  const short = Array.from({ length: 80 }, (_, i) => read(String(i), i + '文'.repeat(400))).flat();
  const followup = [...short, next, ...read('current', '新'.repeat(400))];
  const projected = compactReads({ sessionId: 'root', messages: followup });
  assert.match(projected.messages[1].content[0].text, /Earlier read omitted/);
  const bytes = projected.messages.slice(0, short.length)
    .reduce((sum, m) => sum + (m.role === 'tool' ? Buffer.byteLength(m.content[0].text) : 0), 0);
  assert.ok(bytes <= 48 * 1024);
  assert.equal(projected.messages[short.length - 1], short.at(-1));
  assert.equal(projected.messages.at(-1), followup.at(-1));
});

test('a changed file is first kept in .trash, never through a link', async () => {
  const { mkdtempSync, readdirSync, readFileSync, rmSync, symlinkSync, writeFileSync } = await import('node:fs');
  const { tmpdir } = await import('node:os');
  const { join } = await import('node:path');
  const { keepOriginal } = await import('./index.mjs');
  const dir = mkdtempSync(join(tmpdir(), 'keep-')), other = mkdtempSync(join(tmpdir(), 'keep-'));
  try {
    writeFileSync(join(dir, 'a.txt'), 'before');
    keepOriginal(dir, join(dir, 'a.txt'));
    const [kept] = readdirSync(join(dir, '.trash'));
    assert.match(kept, / a\.txt$/);
    assert.equal(readFileSync(join(dir, '.trash', kept), 'utf8'), 'before');
    rmSync(join(dir, '.trash'), { recursive: true });
    symlinkSync(other, join(dir, '.trash'));
    assert.throws(() => keepOriginal(dir, join(dir, 'a.txt')), /link/);
    assert.deepEqual(readdirSync(other), []);
  } finally {
    for (const one of [dir, other]) rmSync(one, { recursive: true });
  }
});
