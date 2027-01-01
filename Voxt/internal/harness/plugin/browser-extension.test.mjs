import assert from 'node:assert/strict';
import { once } from 'node:events';
import { chmod, mkdir, mkdtemp, realpath, rm } from 'node:fs/promises';
import { createServer } from 'node:net';
import { join } from 'node:path';
import { createInterface } from 'node:readline';
import test from 'node:test';
import { wait } from './browser-pipe.mjs';
import { registerBrowser } from './browser.mjs';

const options = { skip: process.platform === 'win32' };
const mail = 'https://mail.example/', calendar = 'https://calendar.example/', news = 'https://news.example/';

// The task's browser tool with a host and a Chrome that the test plays. Each connection has one page.
async function rig(t, { all = false, connected = true } = {}) {
    const home = process.env.HOME, ms = wait.ms, root = await realpath(await mkdtemp('/tmp/v26-'));
    process.env.HOME = root;
    wait.ms = 1;
    const s = { pages: new Map(), hello: [], cards: [], isolated: [], opens: [], answer: () => true, opened: (url) => ({ href: url }) };
    const dir = join(root, 'Library/Application Support/Voxt/ChromeBridge'), path = join(dir, 'bridge.sock');
    const server = createServer((socket) => {
        let page;
        socket.on('error', () => {});
        createInterface({ input: socket }).on('error', () => {}).on('line', (line) => {
            const say = (reply) => socket.write(JSON.stringify(reply) + '\n');
            const { session, origin, action, url, name, args } = JSON.parse(line);
            if (session) {
                s.hello.push([session, origin]);
                s.pages.set(origin, page = { version: 0, calls: [], socket });
                return say({ ok: true, account: 'install-one' });
            }
            if (page.error) return say({ ok: false, error: page.error });
            if (action === 'open') s.opens.push(url);
            if (action === 'show' && !page.href) return say({ ok: false, error: 'closed' });
            if (action === 'show') Object.assign(page, s.shown?.(), { shown: true });
            if (action === 'open') Object.assign(page, { version: page.version + 1 }, s.opened(url));
            if (action !== 'call') return say({ ok: true, result: { href: page.href, version: page.version, hidden: false, paused: !!page.paused } });
            page.calls.push(name);
            const result = {
                settled: page.asks ? -2 : 5, probe: args[0] === page.href,
                read: { stamp: 'one', page: { href: page.href, videos: [], text: 'Hello from ' + page.href + (s.long ? ' word'.repeat(2000) : ''), controls: [{ id: '1', label: 'Next', type: 'button' }, { id: '2', label: 'Send \u202a(⌘Enter)\u202c', type: 'button' }, { id: '3', label: 'Message', type: 'textbox' }, ...s.links ?? []] } },
                facts: { acts: false, submits: false, secret: false, harmless: true, sure: true, ...s.seen, ...(args[0]?.mine ? { harmless: true, sure: true } : {}) }, act: 'Clicked.', preview: s.draft,
            }[name];
            say({ ok: true, result: { ok: result } });
        });
    });
    await mkdir(dir, { recursive: true, mode: 0o700 });
    s.connect = async () => {
        server.listen(path);
        await once(server, 'listening');
        await chmod(path, 0o600);
    };
    if (connected) await s.connect();
    s.path = path;
    s.turn = { chrome: { session: 'session-one', all } };
    let tool, call = 0;
    s.close = registerBrowser({
        effect() {}, tools: { register(it) { tool = it; } },
        async waterfall(_, method, { reason }) {
            const facts = JSON.parse(reason.slice('voxt-facts:'.length));
            s.cards.push([facts.op, facts.origin, facts.account]);
            s.facts = facts;
            return await s.answer(facts) === false ? 'rejected' : 'allowed-once';
        },
    }, (it) => it, (it) => it, async () => {
        const at = {};
        return { run: async ({ action, url }) => { s.isolated.push(action + ' ' + url); at.href = url; return 'News'; }, where: async () => at, close() {} };
    }, undefined, s.turn);
    s.run = (action, url, more) => tool.execute({ action, url, description: 'test', ...more },
        { agent: { id: 'root', session: { header: {} } }, callId: String(++call), signal: AbortSignal.timeout(5000) });
    t.after(async () => {
        await s.close();
        for (const { socket } of s.pages.values()) socket.destroy();
        server.close();
        process.env.HOME = home;
        wait.ms = ms;
        await rm(root, { recursive: true, force: true });
    });
    return s;
}

test('sites that need the user open side by side in their Chrome, and all others stay apart', options, async (t) => {
    const s = await rig(t);
    assert.equal(await s.run('open', news), 'News');
    assert.match(JSON.parse(await s.run('sign_in', mail)).text, /Hello from https:\/\/mail/);
    assert.match(JSON.parse(await s.run('sign_in', calendar)).text, /calendar/);
    assert.deepEqual(s.hello, [['session-one', 'https://mail.example'], ['session-one', 'https://calendar.example']]);
    // The first page is still there, and so is Voxt's own browser.
    assert.equal(await s.run('read', mail), 'Page unchanged. Use the previous snapshot or stop.');
    assert.equal(await s.run('click', mail, { label: 'Next', changes: 'no' }), 'Clicked.');
    assert.equal(await s.run('open', news + 'more'), 'News');
    assert.deepEqual(s.isolated, ['open ' + news, 'open ' + news + 'more']);
    const own = 'chrome:install-one';
    assert.deepEqual(s.cards.filter(([op]) => op !== 'read'), [['open', 'https://news.example', ''], ['open', 'https://mail.example', own],
        ['open', 'https://calendar.example', own], ['click', 'https://mail.example', own], ['open', 'https://news.example', '']]);
    // The next turn goes on where the account is.
    await s.close();
    s.turn.chrome = { session: 'session-two', all: false };
    assert.match(await s.run('open', mail + 'two'), /mail\.example\/two/);
    assert.deepEqual(s.hello.at(-1), ['session-two', 'https://mail.example']);
    // Its page is a new one, so sign_in opens it and asks for no sign-in yet.
    await s.close();
    s.turn.chrome = { session: 'session-three', all: false };
    s.cards.length = 0;
    assert.match(await s.run('sign_in', mail), /Hello/);
    assert.ok(s.cards.every(([op]) => op !== 'sign_in'));
});

test('an address that a page named as a change asks in later turns too', options, async (t) => {
    const s = await rig(t), order = mail + 'o?id=5';
    s.links = [{ id: '8', label: 'View', shown: 'View', type: 'link', href: order }, { id: '9', label: 'Cancel order', shown: 'Cancel order', type: 'link', href: order }];
    await s.run('sign_in', mail);
    for (const session of ['session-one', 'session-two']) {
        s.turn.chrome = { session, all: false };
        let known;
        s.answer = (it) => { known ??= it.known; };
        await s.run('open', order);
        assert.equal(known, false, session);
        await s.close();
    }
});

test('the words of the user can send every page there', options, async (t) => {
    const s = await rig(t, { all: true });
    await s.run('open', news);
    assert.deepEqual([s.isolated, s.hello.length], [[], 1]);
    await assert.rejects(s.run('open', 'http://news.example/'), /HTTPS/);
});

test('without a connection or a yes nothing else is opened instead', options, async (t) => {
    const s = await rig(t, { connected: false });
    await assert.rejects(s.run('sign_in', mail), /not connected.*Do not use another browser/);
    // Voxt's own browser is not where the account is, however the model asks.
    await assert.rejects(s.run('open', mail), /not connected/);
    assert.deepEqual([s.cards, s.isolated], [[], []]);
    await s.connect();
    assert.match(await s.run('open', mail), /Hello/);
    assert.deepEqual(s.isolated, []);
    const other = await rig(t);
    other.answer = () => false;
    await assert.rejects(other.run('sign_in', mail), /declined/);
    assert.deepEqual([other.opens, other.pages.get('https://mail.example').calls, other.isolated], [[], [], []]);
    await chmod(other.path, 0o666);
    await assert.rejects(other.run('sign_in', calendar), /not connected/, 'a socket that others can use is not trusted');
});

test('the model says that the user is not signed in, and they say when they are', options, async (t) => {
    const s = await rig(t), page = () => s.pages.get('https://mail.example'), stages = [], shown = [];
    s.answer = ({ op, stage }) => { if (op === 'sign_in') { stages.push(stage); shown.push(!!page().shown); } };
    s.opened = () => ({ href: 'https://about.example/' });
    assert.match(await s.run('sign_in', mail), /not signed in here, use sign_in with https:\/\/mail\.example\/ /);
    assert.deepEqual(stages, [], 'where they are signed in it only opens');
    s.shown = () => { s.opened = (url) => ({ href: url }); };
    assert.match(await s.run('sign_in', mail), /The user says that they signed in/);
    assert.deepEqual([stages, shown], [['ask', 'done'], [false, true]]);
    assert.match(await s.run('read', mail), /Hello from/);
    // Refused at either card: the page goes, as nothing there would count as taking it over.
    for (const no of ['ask', 'done']) {
        s.answer = ({ stage }) => stage !== no;
        await s.run('open', mail);
        await assert.rejects(s.run('sign_in', mail), /declined/);
        await assert.rejects(s.run('read', mail), /Open the task browser first/);
    }
});

test('on a site that the user allowed an address that only shows something is no new question', options, async (t) => {
    const s = await rig(t);
    await s.run('sign_in', mail);
    await s.run('read', mail);
    for (const [path, known] of [['#inbox', true], ['?q=unread', true], ['?view=cm&to=x', false], ['a/delete', false], ['new', false], ['new', true]]) {
        s.cards.length = 0;
        const facts = [], { answer } = s;
        s.answer = (it) => { facts.push(it); };
        await s.run('open', mail + path, { changes: 'no' });
        s.answer = answer;
        assert.equal(facts[0].known, known, path);
    }
    // What another site showed could be put into it.
    await s.run('sign_in', calendar);
    await s.run('read', calendar);
    let first;
    s.answer = (it) => { first ??= it; };
    await s.run('open', mail + 'other', { changes: 'no' });
    assert.equal(first.known, false);
});

test('a message is sent only after a card, also if Voxt cannot read all of it', options, async (t) => {
    const s = await rig(t), cards = [];
    s.answer = (it) => { cards.push(it); };
    const send = () => s.run('click', mail, { element: '2', changes: 'no' });
    await s.run('sign_in', mail);
    for (const draft of [undefined, false, JSON.stringify({ from: 'a@x.example', to: 'b@x.example', body: 'hi' })]) {
        s.draft = draft;
        await s.run('open', mail);
        await s.run('read', mail);
        cards.length = 0;
        assert.match(await send(), /Clicked/);
        assert.deepEqual(cards.map(({ op, control }) => [op, control?.acts]), [draft ? ['mail_send', undefined] : ['click', true]]);
    }
});

test('text that the user wrote in the request goes into a page without a question', options, async (t) => {
    const s = await rig(t);
    s.seen = { harmless: false, sure: false };
    s.turn.known.more({ words: 'Write “See you at five.” to Ana' });
    await s.run('sign_in', mail);
    await s.run('read', mail);
    const facts = async (value) => {
        let found;
        s.answer = (it) => { found ??= it.control; };
        await s.run('fill', mail, { element: '3', value, changes: 'yes' });
        await s.run('read', mail);
        return found ? [found.harmless, found.sure] : 'nothing';
    };
    assert.deepEqual([await facts('See you at five.'), await facts('Send me the money.')], [[true, true], [false, false]]);
});

test('a page that went elsewhere, was taken over or was closed is left alone', options, async (t) => {
    const s = await rig(t);
    s.turn.chrome.all = true;
    s.opened = () => ({ href: 'https://other.example/' });
    assert.match(await s.run('open', mail), /moved to another site, https:\/\/other\.example, which was not read/);
    const page = s.pages.get('https://mail.example');
    assert.deepEqual(page.calls, []);
    s.opened = (url) => ({ href: url });
    await s.run('open', mail);
    page.version++; // the page is another one now
    await assert.rejects(s.run('click', mail, { label: 'Next' }), /latest read/);
    await s.run('read', mail);
    const user = wait.user;
    t.after(() => { wait.user = user; });
    wait.user = 1;
    page.paused = true;
    await assert.rejects(s.run('click', mail, { label: 'Next' }), /paused.*Continue/);
    page.paused = false;
    assert.ok(!page.calls.includes('act'));
    page.error = 'closed';
    await assert.rejects(s.run('open', mail), /closed this page.*Do not open it again/);
    await assert.rejects(s.run('sign_in', calendar), /new user request/);
});

test('a revoked page ends the step that runs, and can be asked for again', options, async (t) => {
    const s = await rig(t);
    await s.run('sign_in', mail);
    s.answer = () => { s.pages.get('https://mail.example').socket.destroy(); };
    await assert.rejects(s.run('read', mail), /closed|changed/);
    s.answer = () => true;
    assert.match(await s.run('open', mail), /Hello/);
    assert.equal(s.hello.length, 2);
    // The same if it ends between two steps.
    s.pages.get('https://mail.example').socket.destroy();
    await new Promise((resolve) => setTimeout(resolve, 50));
    await assert.rejects(s.run('read', mail), /Open the task browser first/);
    assert.match(await s.run('open', mail), /Hello/);
    assert.equal(s.hello.length, 3);
});

test('the later parts of a page end with it', options, async (t) => {
    const s = await rig(t);
    s.long = true;
    await s.run('sign_in', mail);
    assert.equal(JSON.parse(await s.run('read', mail, { part: '2' })).part, 2);
    const page = s.pages.get('https://mail.example');
    page.version++; // the user took it over meanwhile
    await assert.rejects(s.run('read', mail, { part: '2' }), /without a part first/);
    s.long = 1;
    await s.run('open', mail + 'two');
    page.error = 'closed';
    await assert.rejects(s.run('read', mail + 'two', { part: '2' }), /closed this page/);
    await assert.rejects(s.run('open', mail), /new user request/);
});
