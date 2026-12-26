import { strict as assert } from 'node:assert';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { runInNewContext } from 'node:vm';
import { page } from './page.mjs';
import { allowedPage, destination, makeTasks } from './task.mjs';

const url = 'https://mail.google.com/';
const session = crypto.randomUUID();
const req = (action, fields) => ({ id: crypto.randomUUID(), session, action, ...(action === 'close' ? {} : { url }), ...fields });

function fixture() {
    const log = [], tab = { id: 3, status: 'complete', url: url + 'mail/u/0/#inbox' };
    const api = {
        action: { setBadgeText: async ({ text }) => log.push(text) },
        i18n: { getMessage: name => name },
        tabs: {
            create: async details => { log.push(details); return tab; },
            group: async ({ tabIds }) => { assert.deepEqual(tabIds, [3]); return tab.groupId = 7; },
            get: async id => { assert.equal(id, 3); return tab; },
            ungroup: async id => log.push(['release', id]),
            remove: async id => log.push(['close', id]),
        },
        tabGroups: { update: async (group, info) => { assert.equal(group, 7); log.push(info); } },
        permissions: { contains: async ({ origins }) => { assert.deepEqual(origins, [url + '*']); return true; } },
        scripting: {
            async executeScript({ target, args: [action, expected] }) {
                assert.equal(target.tabId, 3);
                assert.equal(expected, tab.url);
                if (action !== 'arm') assert.deepEqual(target.documentIds, ['doc']);
                log.push(action);
                return [{ frameId: 0, documentId: 'doc', result: action === 'read' ? { text: 'Inbox' } : true }];
            },
        },
    };
    const tasks = makeTasks(api);
    const control = action => tasks.control(action, tasks.state().approval);
    async function approve() {
        const p = tasks.request(req('open'));
        assert.equal(tasks.state().phase, 'pending');
        await control('approve');
        return p;
    }
    return { tasks, api, control, approve, tab, log };
}

test('manifest never requests host access at install or grants page messaging', () => {
    const json = name => JSON.parse(readFileSync(new URL(name, import.meta.url)));
    const manifest = json('manifest.json');
    assert.deepEqual(manifest.permissions, ['nativeMessaging', 'scripting', 'tabGroups']);
    assert.deepEqual(manifest.optional_host_permissions, ['https://*/*']);
    for (const key of ['content_scripts', 'host_permissions', 'externally_connectable']) assert.equal(manifest[key], undefined);
    assert.deepEqual(Object.keys(json('_locales/zh_CN/messages.json')), Object.keys(json('_locales/en/messages.json')));
});

test('reject ambiguous URLs, login, unrelated redirects and unexpected requests', async () => {
    const { tasks } = fixture();
    for (const raw of ['http://a.test/', 'https://a.test:4321/', 'https://a.test@b.test/', 'https://a.test/login',
        'https://accounts.google.com/', 'https://127.0.0.1/', url + '?q=x', url + '#secret', url + 'sign%69n'])
        assert.equal(destination(raw), undefined);
    assert.ok(allowedPage(new URL(url), url + 'mail/u/0/#inbox'));
    for (const other of ['https://other.test/', url + 'mail/u/0/sent', url + 'mail/u/0/#compose'])
        assert.ok(!allowedPage(new URL(url), other));
    for (const msg of [req('click'), req('open', { extra: 1 }), req('read'), req('close', { url })])
        assert.equal((await tasks.request(msg)).ok, false);
    assert.equal(await tasks.request(req('open', { session: '' })), undefined);
});

test('a fresh grant and fresh task decision are both mandatory; cancellation wakes pending open', async () => {
    const { tasks, log, api, approve } = fixture();
    const first = tasks.request(req('open'));
    const stale = tasks.state().approval;
    await tasks.request(req('close'));
    assert.equal((await first).ok, false);
    const second = tasks.request(req('open'));
    await tasks.control('approve', stale);
    assert.equal(tasks.state().phase, 'pending');
    await tasks.disconnect();
    assert.equal((await second).ok, false);
    api.permissions.contains = async () => false;
    assert.equal((await approve()).ok, false);
    assert.ok(!log.some(item => item.url));
});

test('stopping while Chrome groups or labels the tab releases it and clears the badge', async () => {
    for (const scenario of ['group', 'update', 'moved']) {
        const { tasks, api, control, approve, log, tab } = fixture();
        const stage = scenario === 'update' ? 'update' : 'group';
        const target = stage === 'group' ? api.tabs : api.tabGroups;
        const original = target[stage];
        target[stage] = async (...args) => {
            const result = await original(...args);
            tab.pendingUrl = url;
            if (scenario === 'moved') tab.groupId = 8;
            await control('stop');
            return result;
        };
        assert.equal((await approve()).ok, false);
        assert.deepEqual(tasks.state(), {});
        assert.deepEqual(log.filter(Array.isArray), scenario === 'moved' ? [] : [['release', 3]]);
        assert.deepEqual(log.filter(item => typeof item === 'string'), ['?', '']);
    }
});

test('one approved tab, one session, one document; pause and takeover prevent reads and automatic close', async () => {
    const { tasks, control, approve, log } = fixture();
    assert.equal((await approve()).ok, true);
    assert.equal((await tasks.request(req('open'))).ok, false);
    assert.equal((await tasks.request(req('read', { session: crypto.randomUUID() }))).ok, false);
    assert.equal((await tasks.request(req('read', { url: url + 'mail' }))).ok, false);
    await tasks.request(req('close', { session: crypto.randomUUID() }));
    assert.equal(JSON.parse((await tasks.request(req('read'))).result).text, 'Inbox');
    await tasks.takeover({ tab: { id: 1 }, frameId: 0, documentId: 'doc' });
    assert.equal(tasks.state().phase, 'ready');
    await tasks.takeover({ tab: { id: 3 }, frameId: 0, documentId: 'doc' });
    assert.equal((await tasks.request(req('read'))).ok, false);
    await control('resume');
    assert.equal((await tasks.request(req('read'))).ok, true);
    await control('pause');
    await tasks.disconnect();
    assert.deepEqual(log.at(-1), ['release', 3]);
    assert.deepEqual(log.filter(x => x.url), [{ url, active: false }]);
});

test('revoke, pause or navigate during a read discards the response; close only the owned task tab', async () => {
    for (const change of ['revoke', 'pause', 'navigate', 'close', 'selected', 'selected-late']) {
        const { tasks, control, approve, api, log } = fixture();
        await approve();
        const execute = api.scripting.executeScript;
        api.scripting.executeScript = async args => {
            if (args.args[0] === 'read') {
                if (change === 'revoke') await tasks.revoke([url + '*']);
                if (change === 'pause') { await control('pause'); await control('resume'); }
                if (change === 'navigate') await tasks.changed(3, { status: 'loading' });
                if (['selected', 'selected-late', 'close'].includes(change)) {
                    if (change === 'selected') (await api.tabs.get(3)).active = true;
                    await tasks.request(req('close'));
                }
            }
            if (args.args[0] === 'check' && change === 'selected-late') (await api.tabs.get(3)).active = true;
            return execute(args);
        };
        assert.equal((await tasks.request(req('read'))).ok, false);
        assert.deepEqual(log.filter(entry => entry[0] === 'close'), change === 'close' ? [['close', 3]] : []);
    }
});

test('injected reader ignores sensitive elements, rejects login and common secrets, and bounds text', () => {
    function extract(body, login = false) {
        const el = { closest: () => false, getClientRects: () => [1] };
        const nodes = [{ parentElement: { closest: () => true }, get textContent() { throw Error('form read'); } },
            { parentElement: el, textContent: body }];
        const location = new URL(url);
        const window = { addEventListener() {} };
        const document = { readyState: 'complete', body: {}, querySelector: () => login, createTreeWalker: () => ({ nextNode: () => nodes.shift() }) };
        const result = runInNewContext('const f=' + page.toString() + '; f("arm",url); f("read",url);',
            { location, url, window, top: window, self: location, document, NodeFilter: {}, getComputedStyle: () => ({visibility:'visible'}) });
        return result;
    }
    assert.equal(extract('Inbox', true), null);
    for (const text of ['Verification code 123456', 'API key', '验证码']) assert.equal(extract(text), null);
    assert.equal(extract('Inbox').text, 'Inbox');
    assert.equal(extract('z'.repeat(5000)).text.length, 4096);
    assert.equal(extract('z'.repeat(5000)).truncated, true);
});

test('only the extension popup can connect or approve; a tab cannot impersonate it', async t => {
    const event = () => ({ addListener(fn) { this.fire = fn; } });
    const port = { onDisconnect: event(), onMessage: event(), postMessage: message => replies.push(message) };
    const { api } = fixture();
    const replies = [], hosts = [];
    api.runtime = {
        id: 'test-extension', getURL: path => 'chrome-extension://test-extension/' + path,
        connectNative: name => { hosts.push(name); return port; }, onMessage: event(),
    };
    Object.assign(api.tabs, { onActivated: event(), onRemoved: event(), onUpdated: event(), onReplaced: event() });
    api.permissions.onRemoved = event();
    globalThis.chrome = api;
    t.after(() => { delete globalThis.chrome; });
    await import('./worker.mjs');
    const popup = { id: api.runtime.id, url: api.runtime.getURL('popup.html') };
    const imitate = { ...popup, tab: { id: 3 } };
    const send = (action, approval) => new Promise(resolve => api.runtime.onMessage.fire({ action, approval }, popup, resolve));
    assert.equal(api.runtime.onMessage.fire({ action: 'connect' }, imitate), undefined);
    assert.deepEqual(hosts, []);
    assert.equal((await send('connect')).connected, true);
    assert.deepEqual(hosts, ['dev.voxt.chrome_bridge']);
    const open = port.onMessage.fire(req('open'));
    const { approval } = await send('status');
    assert.equal(api.runtime.onMessage.fire({ action: 'approve', approval }, imitate), undefined);
    assert.equal((await send('status')).phase, 'pending');
    await send('approve', approval);
    await open;
    assert.equal(replies[0].ok, true);
    await api.tabs.onActivated.fire({ tabId: 1 });
    assert.equal((await send('status')).phase, 'ready');
    await api.tabs.onActivated.fire({ tabId: 3 });
    assert.equal((await send('status')).phase, 'paused');
    port.onDisconnect.fire();
    assert.equal((await send('status')).connected, false);
});

test('popup asks Chrome once for a new site and still requires consent for each task', async () => {
    const origin = 'https://mail.example.test';
    const elements = {};
    const element = id => elements[id] ??= { classList: { toggle() {} }, replaceChildren() {}, append() {} };
    const document = { getElementById: element, querySelectorAll: () => [], documentElement: {}, createElement: () => element('site') };
    let refresh, answer, requests = 0, approval = 'first', origins = [];
    const messages = [];
    const chrome = {
        runtime: {
            id: 'voxt-extension',
            async sendMessage(m) {
                if (m.action !== 'status') messages.push([m.action, m.approval]);
                return { phase: 'pending', connected: true, approval, origin, url: origin + '/' };
            },
        },
        i18n: { getMessage: key => key, getUILanguage: () => 'en' },
        permissions: {
            getAll: async () => ({ origins }),
            request: ({ origins: sites }) => {
                assert.equal(sites.join(','), origin + '/*');
                requests++;
                return new Promise(resolve => { answer = resolve; });
            },
        },
    };
    runInNewContext(readFileSync(new URL('./popup.mjs', import.meta.url), 'utf8'), {
        chrome, document, setInterval(fn) { refresh = fn; },
    });
    await refresh();
    assert.equal(element('sitePrompt').hidden, false);
    const first = element('approve').onclick();
    await element('approve').onclick();
    assert.equal(requests, 1);
    assert.equal(element('approve').disabled, true);
    approval = 'second';
    await refresh();
    answer(false);
    await first;
    assert.deepEqual(messages, [['stop', 'first']]);
    const second = element('approve').onclick();
    origins = [origin + '/*'];
    answer(true);
    await second;
    approval = 'third';
    await refresh();
    assert.equal(element('sitePrompt').hidden, true);
    assert.deepEqual(messages, [['stop', 'first'], ['approve', 'second']]);
    await element('approve').onclick();
    assert.deepEqual(messages.at(-1), ['approve', 'third']);
    assert.equal(requests, 2);
    chrome.permissions.request = async () => { throw Error('unavailable'); };
    origins = [];
    await refresh();
    await element('approve').onclick();
    assert.deepEqual(messages.at(-1), ['stop', 'third']);
    assert.equal(element('error').hidden, false);
});
