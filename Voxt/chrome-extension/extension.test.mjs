// The extension with a Chrome that the test plays. chrome-extension.test.mjs beside the plugin runs it in the real one.
import { strict as assert } from 'node:assert';
import { readFileSync, readlinkSync } from 'node:fs';
import { test } from 'node:test';
import { runInNewContext } from 'node:vm';
import { makeTasks } from './task.mjs';

const read = (name) => readFileSync(new URL(name, import.meta.url), 'utf8');
const a = 'https://a.example', b = 'https://b.example';

function fixture() {
    let next = 10;
    const tabs = new Map([[1, { id: 1, windowId: 1, url: a + '/mine', active: true, status: 'complete' }]]), log = [], voxtPage = {}, hook = {};
    const add = (windowId, url, active) => {
        const tab = { id: next++, windowId, url, active, status: 'complete' };
        tabs.set(tab.id, tab);
        return tab;
    };
    const api = {
        action: { setBadgeText: async ({ text }) => log.push('badge ' + text) },
        i18n: { getMessage: (name) => name },
        windows: {
            getLastFocused: async () => hook.none ? Promise.reject(Error('No window')) : { id: 1 },
            get: async () => ({ focused: !!hook.watched }),
            update: async (id, { focused }) => { assert.equal(focused, true); log.push('focus ' + id); },
            create: async ({ url, focused }) => { assert.equal(focused, false); const id = next++; return { id, tabs: [add(id, url, true)] }; },
        },
        tabs: {
            create: async ({ windowId, url, active }) => { assert.equal(active, false, 'behind the tab in front'); await hook.create?.(); return add(windowId, url, active); },
            update: async (id, change) => { log.push('update ' + id); return Object.assign(tabs.get(id), change, hook.slow && change.url ? { pendingUrl: change.url, url: tabs.get(id).url } : {}); },
            get: async (id) => tabs.get(id) ?? Promise.reject(Error('No tab')),
            remove: async (id) => { log.push('remove ' + id); tabs.delete(id); },
        },
    };
    // The function runs where the tab is now.
    const run = (tab, func, args) => runInNewContext('(' + func + ')(...args)', { args, location: new URL(tab.url), document: { hidden: !tab.active }, voxtPage, voxtMark: (paused) => { tab.mark = paused; } });
    api.scripting = { executeScript: async ({ target, files, func, args = [] }) => {
        if (files) { if (files.length > 1) await hook.inject?.(); return [{}]; }
        return [{ result: run(tabs.get(target.tabId), func, args) }];
    } };
    const tasks = makeTasks(api, { step: 1, load: 50 });
    const ask = async (origin, action, more, session = 's') => {
        const { ok, result, error } = await tasks.request({ id: 'x', session, origin, action, ...more });
        return ok ? result : error;
    };
    const open = (origin, session) => ask(origin, 'open', { url: origin + '/' }, session);
    const ours = () => [...tabs.values()].filter((tab) => tab.id >= 10);
    return { tasks, ask, open, tabs, ours, log, voxtPage, hook };
}

test('the extension asks for no more than it uses, and has the page code of the plugin', () => {
    const manifest = JSON.parse(read('manifest.json'));
    assert.deepEqual(manifest.permissions, ['nativeMessaging', 'scripting', 'storage']);
    assert.deepEqual(manifest.host_permissions, ['https://*/*']);
    for (const key of ['content_scripts', 'externally_connectable', 'optional_permissions']) assert.equal(manifest[key], undefined);
    assert.equal(readlinkSync(new URL('browser-world.js', import.meta.url)), '../internal/harness/plugin/browser-world.js');
    const [en, zh] = ['en', 'zh_CN'].map((name) => JSON.parse(read(`_locales/${name}/messages.json`)));
    assert.deepEqual(Object.keys(zh), Object.keys(en));
    const used = [...(read('popup.html') + read('popup.mjs') + read('takeover.js') + read('task.mjs') + read('manifest.json')).matchAll(/'(\w+)'|"(\w+)"|__MSG_(\w+)__/g)].map((m) => m[1] ?? m[2] ?? m[3]);
    assert.deepEqual(Object.keys(en).filter((key) => !used.includes(key)), []);
});

test('a task has a tab for each site, behind the one the user sees', async () => {
    const { ask, open, ours, tabs, tasks, log } = fixture();
    await open(a);
    await open(b);
    await open(a, 'another');
    const [one, two, three] = ours();
    assert.deepEqual([one, two, three].map((tab) => [tab.windowId, tab.active]), Array(3).fill([1, false]));
    assert.equal(tabs.get(1).active, true);
    assert.ok(!log.some((line) => /^focus/.test(line)));
    assert.deepEqual(tasks.state(), { sites: [a, b, a], paused: false });
    assert.equal((await ask(a, 'where')).href, a + '/');
    assert.equal(await ask('https://c.example', 'where'), 'closed');
    assert.equal(await ask(a, 'call', { name: 'constructor' }), 'unknown function');
    await ask(a, 'close');
    assert.deepEqual(ours(), [two, three]);
    await tasks.disconnect();
    assert.deepEqual([...tabs.keys()], [1]);
});

test('a page that went to another site is neither read nor told', async () => {
    const { ask, open, ours, voxtPage } = fixture();
    voxtPage.read = () => assert.fail('read');
    await open(a);
    ours()[0].url = b + '/secret?code=1';
    assert.equal((await ask(a, 'where')).href, b + '/');
    assert.deepEqual({ ...await ask(a, 'call', { name: 'read' }) }, { error: 'Another site' });
});

test('taking over stops a click that is on its way', async () => {
    for (const how of ['takeover', 'stop', 'popup', 'close']) {
        const { tasks, ask, open, ours, voxtPage, hook, log } = fixture();
        voxtPage.act = () => assert.fail('clicked after ' + how);
        await open(a);
        const [tab] = ours();
        tab.active = true;
        const { version } = await ask(a, 'where');
        hook.inject = () => {
            if (how === 'popup') return tasks.stop();
            if (how === 'close') return ask(a, 'close');
            return tasks.used({ action: how }, { tab, origin: a });
        };
        assert.equal(await ask(a, 'call', { name: 'act' }), how === 'takeover' ? 'paused' : 'closed');
        hook.inject = undefined;
        if (how !== 'close') assert.equal(await open(a), how === 'takeover' ? 'paused' : 'closed', 'for as long as the task goes on');
        if (how !== 'takeover') continue;
        assert.equal(log.at(-1), 'badge II');
        assert.ok((await ask(a, 'where')).version > version, 'what was read no longer holds');
    }
});

test('the user can watch, takes over by using a page, and gives it back', async () => {
    const { tasks, ask, open, ours, voxtPage, log } = fixture();
    voxtPage.act = () => ({ ok: 'Clicked.' });
    const settled = () => new Promise((resolve) => setTimeout(resolve, 5));
    await open(a);
    await open(b);
    const [one, two] = ours(), act = (origin = b) => ask(origin, 'call', { name: 'act' }).then((r) => r.ok ?? r);
    two.active = true;
    assert.equal(await act(), 'Clicked.', 'while they look');
    assert.equal(await act(a), 'Clicked.');
    await settled();
    assert.deepEqual([one.mark, two.mark], [false, false]);
    for (const back of ['resume', 'window', 'tab', 'late']) {
        two.active = back !== 'late';
        const { version } = await ask(b, 'where');
        await tasks.used({ action: 'takeover' }, { tab: two, origin: b });
        if (back === 'late') { // they had left before the page told it
            assert.ok((await ask(b, 'where')).version > version);
            assert.equal(await act(), 'Clicked.');
            continue;
        }
        await tasks.left(1);
        await tasks.left(1, two.id);
        await tasks.left(2, 99); // a tab of another window
        two.windowId = 2; // they give the page a window of its own
        await tasks.left(1, 1);
        await tasks.left(2);
        await settled();
        assert.deepEqual([one.mark, two.mark, log.at(-1)], [true, true, 'badge II'], 'all pages of the task are theirs');
        assert.deepEqual([await act(), await act(a)], ['paused', 'paused']);
        two.windowId = 1;
        two.active = back !== 'tab';
        if (back === 'window') await tasks.left(-1);
        else if (back === 'tab') await tasks.left(1, 1);
        else await tasks.used({ action: 'resume' }, { tab: two, origin: b });
        await settled();
        assert.deepEqual([one.mark, two.mark, log.at(-1)], [false, false, 'badge ON']);
        assert.equal(await act(), 'Clicked.');
    }
    await tasks.used({ action: 'stop' }, { tab: { id: 1 }, origin: a });
    await tasks.used({ action: 'stop' }, { tab: two, origin: a });
    assert.equal(await act(), 'Clicked.', 'no other tab or site has a say');
    // A page that comes up says it too, and one of another site is not touched.
    one.mark = two.mark = undefined;
    two.url = 'https://c.example/';
    for (const tab of [one, two]) tasks.changed(tab.id, { status: 'complete' });
    await settled();
    assert.deepEqual([one.mark, two.mark], [false, undefined]);
    // What they went to stays theirs.
    two.active = false;
    one.active = true;
    await ask(b, 'close');
    await ask(a, 'close');
    assert.deepEqual([ours(), one.mark, one.autoDiscardable, two.autoDiscardable], [[one], undefined, true, false]);
});

test('a page comes to the front only for a sign-in, which is not taking over', async () => {
    const { tasks, ask, open, ours, log } = fixture();
    await open(a);
    const [page] = ours(), use = () => tasks.used({ action: 'takeover' }, { tab: page, origin: a });
    assert.equal(page.active, false);
    await ask(a, 'show');
    assert.deepEqual([page.active, log.filter((line) => line.startsWith('focus'))], [true, ['focus 1']]);
    await use();
    assert.equal(await open(a), null);
    await use();
    assert.equal(await open(a), 'paused');
    await tasks.used({ action: 'resume' }, { tab: page, origin: a });
    // Also if they take over while the next page is on its way.
    log.length = 0;
    const next = open(a);
    await use();
    assert.equal(await next, 'paused');
    assert.ok(!log.some((line) => line.startsWith('update')));
});

test('a takeover told after they went elsewhere still stops the page that was on its way', async () => {
    const { tasks, ask, open, ours } = fixture();
    await open(a);
    const [page] = ours(), before = page.url, url = a + '/next';
    const next = ask(a, 'open', { url });
    page.active = false;
    await tasks.used({ action: 'takeover' }, { tab: page, origin: a });
    assert.deepEqual([await next, page.url], ['changed', before]);
    assert.deepEqual([await ask(a, 'open', { url }), page.url], [null, url]);
});

test('a page that Chrome would not open leaves no task behind', async () => {
    const { ask, open, log, hook } = fixture();
    hook.create = () => { throw Error('No tab'); };
    assert.equal(await open(a, 'one'), 'No tab');
    hook.create = undefined;
    await open(b, 'two');
    const badge = () => log.findLast((line) => line.startsWith('badge'));
    assert.equal(badge(), 'badge ON');
    await ask(b, 'close', {}, 'two');
    assert.equal(badge(), 'badge ', 'Voxt has no page in this Chrome now');
});

test('a Chrome without a window gets one, which goes unless the user is there', async () => {
    for (const watched of [false, true]) {
        const { ask, open, ours, hook } = fixture();
        Object.assign(hook, { none: true, watched });
        await open(a);
        assert.notEqual(ours()[0].windowId, 1);
        await ask(a, 'close');
        assert.equal(ours().length, watched ? 1 : 0);
    }
});

test('a page that does not come leaves the one before it unread', async () => {
    const { ask, open, ours, hook, voxtPage } = fixture();
    voxtPage.read = () => assert.fail('read');
    await open(a);
    hook.slow = true;
    assert.equal(await open(a), 'slow');
    assert.deepEqual({ ...await ask(a, 'call', { name: 'read' }) }, { error: 'Page changed' });
    // One that is there and only goes on loading can be read.
    Object.assign(ours()[0], { pendingUrl: undefined, status: 'loading' });
    hook.slow = false;
    assert.equal(await open(a), null);
});

test('one page cannot end the work of all tasks with a long reply', async () => {
    const { ask, open, voxtPage } = fixture();
    voxtPage.preview = () => ({ ok: 'x'.repeat(5 << 20) });
    await open(a);
    assert.equal(await ask(a, 'call', { name: 'preview' }), 'too large');
});

test('what the user does with the tabs counts', async () => {
    const { tasks, ask, open, ours, tabs } = fixture();
    // They close one: the task is over here.
    await open(a);
    await open(b);
    const [one, two] = ours();
    tabs.delete(one.id);
    await tasks.removed(one.id);
    assert.equal(tabs.has(two.id), false);
    assert.equal(await open(b), 'closed');
    // They move one to another window: the task goes on there.
    await open(a, 't');
    const [moved] = ours();
    moved.windowId = 2;
    assert.equal((await ask(a, 'where', {}, 't')).href, a + '/');
    await tasks.disconnect();
    assert.deepEqual(ours(), []);
});

test('a page that comes up after its task ended is closed', async () => {
    const { ask, open, ours, hook } = fixture();
    hook.create = () => ask(a, 'close');
    assert.equal(await open(a), 'closed');
    assert.deepEqual(ours(), []);
});

test('only the popup connects, and no page can speak for it', async (t) => {
    const event = () => ({ addListener(fn) { this.fire = fn; } });
    const sent = [], port = { onDisconnect: event(), onMessage: event(), postMessage: (message) => sent.push(message), disconnect() {} };
    const store = {};
    const chrome = globalThis.chrome = {
        runtime: { id: 'x', getURL: (path) => 'chrome-extension://x/' + path, connectNative: () => port, onMessage: event() },
        storage: { local: { get: async () => ({ ...store }), set: async (more) => Object.assign(store, more) } },
        action: { setBadgeText: async () => {} }, tabs: { onRemoved: event(), onUpdated: event(), onActivated: event() }, windows: { onFocusChanged: event() },
    };
    t.after(() => { delete globalThis.chrome; });
    await import('./worker.mjs');
    const popup = { id: 'x', url: 'chrome-extension://x/popup.html' };
    const send = (action) => new Promise((resolve) => chrome.runtime.onMessage.fire({ action }, popup, resolve));
    for (const sender of [{ ...popup, tab: { id: 3 } }, { ...popup, id: 'y' }]) assert.equal(chrome.runtime.onMessage.fire({ action: 'connect' }, sender), undefined);
    assert.equal((await send('status')).connected, false);
    assert.equal((await send('connect')).connected, true);
    assert.deepEqual(sent, [{ ok: true, version: 2, account: store.account }]);
    await port.onMessage.fire({ id: '1', session: 's', origin: a, action: 'where' });
    assert.deepEqual(sent[1], { id: '1', ok: false, error: 'closed' });
    const { account } = store;
    port.onDisconnect.fire();
    assert.equal((await send('status')).connected, false);
    await send('connect');
    assert.equal(sent.at(-1).account, account, 'this Chrome keeps its name');
});
