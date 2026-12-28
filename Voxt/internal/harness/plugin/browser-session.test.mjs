import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import test from 'node:test';
import { createContext, runInContext } from 'node:vm';
import { registerBrowser, taskBrowser } from './browser.mjs';

const origin = 'https://mail.example', url = origin + '/mail/#inbox';
const labels = { site: 'Site', active: 'Active', paused: 'Paused', outside: 'Outside' };
const click = { action: 'click', url, element: '1', label: 'Archive' };
// Enough of an element to run the real selectors: a tag, attributes, and what Chrome derives from them.
function node(tag, attrs = {}, text = '', more = {}) {
    const attr = name => attrs[name] ?? null;
    return {
        tagName: tag.toUpperCase(), innerText: text, isConnected: true, clicks: 0,
        ...(tag === 'a' && attrs.href ? (({ href, protocol, username, password }) => ({ href, protocol, username, password }))(new URL(attrs.href, url)) : {}),
        getClientRects: () => [1], getAttribute: attr, closest: () => null, dispatchEvent() {},
        matches: selectors => selectors.split(',').some(selector => {
            const [, name, tests] = /^([a-z]*)(.*)$/.exec(selector);
            return (!name || name === tag) && [...tests.matchAll(/\[([a-z]+)(?:=([a-z]+))?\]/g)]
                .every(([, key, value]) => value ? attr(key) === value : attr(key) !== null);
        }),
        click() { this.clicks++; },
        ...more,
    };
}
const fresh = () => new AbortController().signal;

// Exercise the actual pipe, serialized page functions and marker without Chrome.
function fixture(visible = false) {
    const events = {}, calls = [], kills = [];
    const listen = (name, fn) => events[name] = fn;
    const element = () => ({
        style: {}, attachShadow: element,
        append(child) { child.isConnected = true; },
    });
    const button = node('button', {}, click.label);
    const document = {
        readyState: 'complete', hidden: true, hasFocus: () => false, title: 'Inbox',
        documentElement: element(), head: { querySelector: () => null }, body: { innerText: 'Inbox' },
        createElement: element, addEventListener: listen,
        querySelector: selector => selector.startsWith('a[') || document.login ? button : null,
        querySelectorAll: selector => selector === 'video' ? [] : [button],
    };
    const world = createContext({
        origin, location: new URL(url), document, addEventListener: listen, clearTimeout,
        MutationObserver: class { disconnect() {} observe() {} },
        getComputedStyle: e => ({ visibility: 'visible', cursor: e.cursor }), Event: class {},
    });
    world.self = world.window = world.top = world;
    const input = Object.assign(new EventEmitter(), { writable: true, destroy() { this.writable = false; } });
    const output = Object.assign(new EventEmitter(), { setEncoding() {}, destroy() { this.destroyed = true; } });
    const child = Object.assign(new EventEmitter(), {
        stdio: [,,,input,output], pid: 42, exitCode: null, signalCode: null, kill: signal => kills.push(signal),
    });
    const send = data => output.emit('data', JSON.stringify(data) + '\0');
    const state = { child, output, button, world, events, document, calls, kills, send, removed: 0, windowState: 'normal' };
    state.navigate = (href, same = false) => {
        world.location = new URL(href);
        world.origin = world.location.origin;
        send({ sessionId: 'task', method: same ? 'Page.navigatedWithinDocument' : 'Page.frameNavigated',
            params: same ? { frameId: 'main', url: href } : { frame: { id: 'main', url: href } } });
    };
    input.write = raw => {
        const { id, method, params } = JSON.parse(raw.slice(0, -1));
        calls.push(method);
        if (method === 'Browser.close' || method === state.hang) return;
        if (method === state.fail) return send({ id, error: {} });
        let result = {};
        switch (method) {
            case 'Target.getTargets': result.targetInfos = [{ type: 'page', url: 'about:blank', targetId: 'task' }]; break;
            case 'Target.attachToTarget': result.sessionId = 'task'; break;
            case 'Page.addScriptToEvaluateOnNewDocument': state.script = params.source; break;
            case 'Page.navigate':
                state.navigate(state.redirect ?? params.url);
                if (state.script) runInContext(state.script, world);
                break;
            case 'Page.getFrameTree': {
                // Chrome reports the fragment apart from the address.
                const { href, hash } = world.location;
                result.frameTree = { frame: { id: 'main', url: href.slice(0, href.length - hash.length), urlFragment: hash } };
                break;
            }
            case 'Page.createIsolatedWorld': result.executionContextId = 1; break;
            case 'Browser.getWindowForTarget': result = { windowId: 1, bounds: { windowState: state.windowState } }; break;
            case 'Browser.setWindowBounds': state.windowState = params.bounds.windowState; break;
            case 'Runtime.callFunctionOn':
                try {
                    const fn = runInContext('(' + params.functionDeclaration + ')', world);
                    result.result = { value: fn(...(params.arguments || []).map(arg => arg.value)) };
                } catch (error) {
                    result.exceptionDetails = { text: String(error) };
                }
        }
        send({ id, result });
    };
    state.browser = taskBrowser(child, async () => { state.removed++; }, visible, labels);
    state.run = args => state.browser.run(args, fresh());
    return state;
}

async function ready(visible = true) {
    const s = fixture(visible);
    await s.run({ action: 'open', url });
    if (visible) assert.equal(await s.browser.resume(origin), url);
    await s.run({ action: 'read', url });
    return s;
}

test('a retained SPA button is bound to the read URL, including before navigation events arrive', async () => {
    for (const visible of [false, true]) {
        const s = await ready(visible);
        const next = origin + '/mail/#other';
        s.world.location.href = next;
        await assert.rejects(s.browser.preview({ ...click, url: next }), /changed/);
        await assert.rejects(s.run({ ...click, url: next }), /changed/);
        await s.run({ action: 'read', url: next });
        s.navigate(url, true);
        s.navigate(next, true);
        await assert.rejects(s.run({ ...click, url: next }), /latest read/);
        assert.equal(s.button.clicks, 0);
        await s.run({ action: 'read', url: next });
        await s.run({ ...click, url: next });
        assert.equal(s.button.clicks, 1);
    }
});

test('restoring a window with a hidden task tab and taking focus both require fresh reads', async () => {
    const s = await ready();
    assert.equal(await s.browser.verify(new URL(url), fresh()), undefined);
    s.windowState = 'normal';
    await assert.rejects(s.run(click), /paused/);
    s.windowState = 'minimized';
    await assert.rejects(s.run(click), /latest read/);
    for (const name of ['focus', 'visibilitychange', 'pagehide']) {
        await s.run({ action: 'read', url });
        s.document.hidden = false;
        s.events[name]();
        s.document.hidden = true;
        await assert.rejects(s.browser.preview(click), /changed/);
        await assert.rejects(s.run(click), /changed/);
    }
    assert.equal(s.button.clicks, 0);
    await s.run({ action: 'read', url });
    await s.run(click);
    assert.equal(s.button.clicks, 1);
});

// A page that is still loading is not returned by the open.
async function openOnly(s, tool) {
    s.document.readyState = 'loading';
    await tool.run({ action: 'open', url });
    s.document.readyState = 'complete';
}

function toolFor(s) {
    let tool;
    const reasons = [];
    const end = registerBrowser({
        effect() {}, tools: { register(t) { tool = t; } },
        waterfall(_, method, req) {
            reasons.push(req.reason);
            return s.approve?.(req) ?? 'allowed-once';
        },
    }, x => x, x => x, async () => s.browser);
    return { end, reasons, run: (args, signal = fresh()) => tool.execute(args, {
        agent: { session: { header: {} } }, signal, callId: 'test',
    }) };
}

test('only verified same-origin reads offer site approval, and crossing away and back revokes it', async () => {
    const s = fixture(), tool = toolFor(s);
    await openOnly(s, tool);
    await tool.run({ action: 'read', url });
    await tool.run(click);
    assert.deepEqual(tool.reasons, ['voxt-browser-action', 'voxt-browser-read:' + origin, 'voxt-browser-action']);
    s.approve = () => { s.navigate('https://outside.example/'); s.navigate(url); };
    await assert.rejects(tool.run({ action: 'read', url }), /changed during approval/);
    s.approve = undefined;
    await tool.run({ action: 'read', url });
    assert.equal(tool.reasons.at(-1), 'voxt-browser-action');
    assert.equal(s.script, undefined);
});

test('an approved open offers site approval again, on another site and after a read that came too early', async () => {
    const s = fixture(), tool = toolFor(s), other = 'https://news.example/list?p=2';
    s.document.readyState = 'loading';
    await tool.run({ action: 'open', url });
    await tool.run({ action: 'read', url });
    assert.equal(tool.reasons.at(-1), 'voxt-browser-action');
    s.document.readyState = 'complete';
    for (const next of [other, url]) {
        await tool.run({ action: 'open', url: next });
        await tool.run({ action: 'read', url: next });
        assert.equal(tool.reasons.at(-1), 'voxt-browser-read:' + new URL(next).origin);
    }
});

test('login signals and failed checks fall back to ordinary approval', async () => {
    for (const situation of ['login', 'error', 'signin']) {
        const s = fixture(), tool = toolFor(s);
        const target = situation === 'signin' ? origin + '/signin' : url;
        await tool.run({ action: 'open', url: target });
        if (situation === 'login') s.document.login = true;
        if (situation === 'error') s.fail = 'Page.getFrameTree';
        s.approve = () => 'rejected';
        await assert.rejects(tool.run({ action: 'read', url: target }), /declined/);
        assert.equal(tool.reasons.at(-1), 'voxt-browser-action', situation);
    }
});

test('a redirect names the final address and only that address is offered for approval', async () => {
    for (const to of ['https://www.mail.example/mail/', origin + '/mail/en', url + '/1']) {
        const s = fixture(), tool = toolFor(s);
        s.redirect = to;
        s.document.title = s.document.body.innerText = 'Unapproved text';
        const opened = await tool.run({ action: 'open', url });
        assert.ok(opened.includes(' ' + to + ' '), opened);
        for (const args of [{ action: 'read', url }, click]) {
            await assert.rejects(tool.run(args), error => error.message.includes(' ' + to + ' ') && !/Unapproved/.test(error.message));
        }
        assert.equal(tool.reasons.length, 1, 'a stale address must not cost an approval');
        assert.ok(!s.calls.includes('Page.createIsolatedWorld'), 'nothing on the page was inspected');
        // The new address still needs its own decision, and site consent stays with the origin first opened.
        s.approve = () => 'rejected';
        await assert.rejects(tool.run({ action: 'read', url: to }), /declined/);
        s.approve = undefined;
        assert.equal(tool.reasons.at(-1), new URL(to).origin === origin ? 'voxt-browser-read:' + origin : 'voxt-browser-action');
        assert.equal(tool.reasons.length, 2);
    }
});

test('a redirect to a sign-in page or an unusable address is not offered for reading', async () => {
    for (const [to, says, from = url] of [
        ['https://id.example/login?state=private', /sign-in page at https:\/\/id\.example\. Do not read/],
        ['https://user:private@mail.example/', /cannot be used/],
        ['data:text/plain,private', /cannot be used/],
        [origin + '/private' + 'x'.repeat(2048), /cannot be used/],
        ['https://id.example/oauth2/start?state=private', /sign-in page at https:\/\/id\.example\. Do not read/, origin + '/login'],
        [origin + '/login/start?state=private', /sign-in page/, origin + '/login'],
    ]) {
        const s = fixture(), tool = toolFor(s);
        s.redirect = to;
        const opened = await tool.run({ action: 'open', url: from });
        assert.match(opened, says);
        assert.doesNotMatch(opened, /private/);
        await assert.rejects(tool.run({ action: 'read', url: from }), says);
        assert.equal(tool.reasons.length, 1);
    }
});

test('the address of a mailbox window is not reported while the user holds it or outside the mailbox', async () => {
    const s = await ready();
    s.navigate(origin + '/mail/#inbox/1', true);
    assert.match(await s.browser.moved(new URL(url), fresh()), /#inbox\/1 /);
    s.navigate(origin + '/mail/#inbox?compose=new', true);
    assert.match(await s.browser.moved(new URL(url), fresh()), /compose=new /);
    s.windowState = 'normal';
    assert.equal(await s.browser.moved(new URL(url), fresh()), undefined);
    s.windowState = 'minimized';
    // Where the user left the window can hold what they searched for.
    for (const view of ['/mail/#search/private', '/mail/#label/private', '/mail/?q=private', '/mail/private']) {
        s.navigate(origin + view, true);
        const said = await s.browser.moved(new URL(url), fresh());
        assert.match(said, /another view/);
        assert.doesNotMatch(said, /private/);
    }
    s.navigate('https://outside.example/private');
    assert.doesNotMatch(await s.browser.moved(new URL(url), fresh()), /outside|private/);
});

test('cancel or dispose frees busy even when the approval provider ignores abort', async () => {
    for (const abort of [true, false]) {
        const s = fixture(), tool = toolFor(s), controller = new AbortController();
        s.approve = () => new Promise(() => {});
        const pending = tool.run({ action: 'open', url }, controller.signal);
        if (abort) controller.abort();
        else tool.end();
        await assert.rejects(pending, /aborted|closed/);
        assert.equal(s.calls.length, 0);
        s.approve = undefined;
        await tool.run({ action: 'open', url });
    }
});

test('abort rejects a silent pipe and exit cleans once without waiting for inherited pipes', async t => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const s = fixture(), other = fixture(), controller = new AbortController();
    s.hang = 'Target.getTargets';
    const pending = s.browser.run({ action: 'open', url }, controller.signal);
    controller.abort();
    await assert.rejects(pending, /closed/);
    const done = s.browser.close();
    assert.deepEqual(s.calls, ['Target.getTargets', 'Browser.close']);
    t.mock.timers.tick(1000);
    assert.deepEqual(s.kills, ['SIGTERM']);
    t.mock.timers.tick(1500);
    assert.deepEqual(s.kills, ['SIGTERM', 'SIGKILL']);
    s.child.signalCode = 'SIGKILL';
    s.child.emit('exit');
    await done;
    assert.ok(s.output.destroyed);
    s.child.emit('close');
    assert.equal(s.removed, 1);
    assert.deepEqual(other.calls, []);
    assert.deepEqual(other.kills, []);
    await other.run({ action: 'open', url });
});

test('a login form appearing during site approval prevents the read', async () => {
    const s = fixture(), tool = toolFor(s);
    await openOnly(s, tool);
    s.approve = () => { s.document.login = true; };
    await assert.rejects(tool.run({ action: 'read', url }), /changed/);
    assert.equal(tool.reasons.at(-1), 'voxt-browser-read:' + origin);
    assert.equal(s.world.voxtControls, undefined);
    s.approve = undefined;
    s.document.login = false;
    await tool.run({ action: 'read', url });
    assert.equal(tool.reasons.at(-1), 'voxt-browser-action');
});

test('unrelated detach is ignored, target detach and pipe EOF each close once', async () => {
    for (const eof of [true, false]) {
        const s = await ready(false);
        const detach = sessionId => s.send({ method: 'Target.detachedFromTarget', params: { sessionId } });
        detach('other');
        assert.ok(!s.calls.includes('Browser.close'));
        if (eof) s.output.emit('end');
        else detach('task');
        await assert.rejects(s.run({ action: 'read', url }), /closed/);
        s.child.exitCode = 0;
        s.child.emit('exit');
        await s.browser.close();
        assert.equal(s.calls.filter(m => m === 'Browser.close').length, 1);
        assert.equal(s.removed, 1);
    }
});

test('only consecutive identical reads are shortened and a click requires a full snapshot', async () => {
    const s = fixture(), tool = toolFor(s);
    await openOnly(s, tool);
    const read = () => tool.run({ action: 'read', url });
    const first = await read();
    assert.equal(JSON.parse(first).text, 'Inbox');
    assert.equal(await read(), 'Page unchanged. Use the previous snapshot or stop.');
    s.document.body.innerText = 'New';
    assert.equal(JSON.parse(await read()).text, 'New');
    await tool.run(click);
    assert.equal(JSON.parse(await read()).text, 'New');
});

test('a long page is read in parts from the one approved snapshot', async () => {
    const s = fixture(), tool = toolFor(s);
    const read = part => tool.run({ action: 'read', url, ...(part ? { part } : {}) });
    s.document.body.innerText = 'x'.repeat(6000) + 'end';
    s.document.querySelectorAll = selector => selector === 'video' ? [] : Array(100).fill(s.button);
    await openOnly(s, tool);
    await assert.rejects(read('2'), /without a part first/);
    const first = JSON.parse(await read());
    assert.deepEqual([first.text.length, first.controls.length, first.part, first.parts, first.truncated], [4096, 60, 1, 2, undefined]);
    // What the page shows after the approval is not part of what was approved.
    s.document.body.innerText = 'x'.repeat(6000) + 'new';
    const calls = s.calls.length, second = JSON.parse(await read('2'));
    assert.equal(first.text + second.text, 'x'.repeat(6000) + 'end');
    assert.deepEqual([second.controls.length, second.controls[0][0]], [40, '61']);
    assert.equal(s.calls.length, calls);
    assert.equal(tool.reasons.length, 2, 'the open and one read');
    for (const part of ['0', '3', '1.5', 'all']) await assert.rejects(read(part), /parts 1 to 2/);
    await assert.rejects(tool.run({ action: 'read', url: origin + '/mail/other', part: '2' }), /without a part first/);
    await assert.rejects(tool.run({ ...click, part: '2' }), /Only a page read/);
    // A change below the first part is a changed page.
    assert.notEqual(await read(), 'Page unchanged. Use the previous snapshot or stop.');
    await tool.run(click);
    await assert.rejects(read('2'), /without a part first/);
    await read();
    s.navigate(url, true);
    await read('2');
    s.navigate(origin + '/mail/#other', true);
    await assert.rejects(read('2'), /without a part first/);
    assert.equal(tool.reasons.length, 5);
});

test('only an address that a page read on this site lists is reported as its link', async () => {
    const s = fixture(), tool = toolFor(s);
    const listed = origin + '/mail/list?p=2';
    const links = [node('a', { href: '/mail/list?p=2' }, 'Next'), node('a', { href: 'https://outside.example/?p=2' }, 'Away')];
    s.document.querySelectorAll = selector => selector === 'video' ? [] : links;
    const reason = async address => {
        const asked = tool.reasons.length;
        await tool.run({ action: 'open', url: address }).catch(() => {});
        return tool.reasons[asked];
    };
    await openOnly(s, tool);
    assert.equal(await reason(listed), 'voxt-browser-action', 'nothing was read yet');
    await tool.run({ action: 'open', url });
    await tool.run({ action: 'read', url });
    assert.equal(await reason(origin + '/mail/list?p=2&q=words'), 'voxt-browser-action');
    assert.equal(await reason(listed), 'voxt-browser-link:' + origin);
    assert.equal(await reason(listed), 'voxt-browser-link:' + origin, 'also after leaving the page that lists it');
    assert.equal(await reason('https://outside.example/?p=2'), 'voxt-browser-action');
    assert.equal(await reason(listed), 'voxt-browser-action', 'not once the task left the site');
});

test('an open returns its page under the read decision, and nothing when that cannot be asked', async () => {
    const s = fixture(), tool = toolFor(s);
    const page = JSON.parse(await tool.run({ action: 'open', url }));
    assert.equal(page.controls.length, 1);
    assert.deepEqual(tool.reasons, ['voxt-browser-action', 'voxt-browser-read:' + origin]);
    assert.match(await tool.run({ action: 'open', url: origin + '/signin' }), /Read the requested URL separately/);
    assert.equal(tool.reasons.length, 3, 'a sign-in page is not offered');
    s.approve = () => tool.reasons.length < 5;
    await assert.rejects(tool.run({ action: 'open', url }), /declined/);
    await assert.rejects(tool.run({ action: 'read', url }), /new user request/);
});

test('a snapshot has a ceiling and says so', async () => {
    const s = fixture();
    s.document.body.innerText = 'x'.repeat(100001);
    s.document.querySelectorAll = selector => selector === 'video' ? [] : Array(601).fill(s.button);
    await s.run({ action: 'open', url });
    const first = JSON.parse(await s.run({ action: 'read', url }));
    assert.deepEqual([first.truncated, first.parts], [true, 25]);
    assert.equal(JSON.parse(s.browser.whole()).controls.length, 600);
});

test('long addresses spread controls over more parts', async () => {
    const s = fixture(), links = Array.from({ length: 60 }, (_, i) => node('a', { href: '/' + i + 'x'.repeat(250) }, 'Link ' + i));
    s.document.querySelectorAll = selector => selector === 'video' ? [] : links;
    await s.run({ action: 'open', url });
    const pages = [JSON.parse(await s.run({ action: 'read', url }))];
    for (let n = 2; n <= pages[0].parts; n++) pages.push(JSON.parse(s.browser.part(new URL(url), n)));
    assert.ok(pages.length > 1 && pages.every(page => JSON.stringify(page.links).length < 8400));
    assert.deepEqual(pages.flatMap(page => page.links), links.map((link, i) => [link.innerText, '/' + i + 'x'.repeat(250)]));
});

test('a button is named by what it shows, so a send button is still checked', async () => {
    const s = fixture(), tool = toolFor(s);
    const send = node('input', {}, '', { type: 'submit', value: 'Send', name: 'go' });
    const all = [send, node('button', {}, '', { type: 'submit', name: 'pay' }), node('input', {}, '', { type: 'text', name: 'city' })];
    s.document.querySelectorAll = selector => selector === 'video' ? [] : all;
    await openOnly(s, tool);
    const { controls } = JSON.parse(await tool.run({ action: 'read', url }));
    assert.deepEqual(controls.map(c => c[2]), ['Send', 'city']);
    await assert.rejects(tool.run({ action: 'click', url, element: '1', label: 'Send' }), /Could not verify the sender, recipients/);
    assert.equal(send.clicks, 0);
    assert.equal(tool.reasons.length, 2);
});

const option = (text, index) => ({ text, index });
function varied(s) {
    const options = ['Newest first', 'Oldest first', 'Same', 'Same'].map(option);
    const rows = {
        plain: node('tr', {}, 'From\tTopic'),
        row: node('tr', {}, 'Ana\n\tPlan', { cursor: 'pointer' }),
        roleRow: node('div', { role: 'row', tabindex: '-1' }, 'Ben Notes'),
        roleLink: node('div', { role: 'link' }, 'Details'),
        tab: node('div', { role: 'tab' }, 'Updates'),
        menu: node('div', { role: 'menuitem' }, 'Mark as read'),
        item: node('div', { role: 'option' }, 'Message one'),
        next: node('a', { href: '/mail/next' }, 'Next'),
        folder: node('a', { href: '#sent' }, 'Sent'),
        post: node('a', { href: 'mailto:a@mail.example' }, 'Write'),
        secret: node('a', { href: 'https://user:private@mail.example/' }, 'Private'),
        long: node('a', { href: '/' + 'x'.repeat(3000) }, 'Long'),
        drawing: node('a', { href: '/svg' }, 'Drawing', { href: {}, protocol: undefined }),
        password: node('input', { 'aria-label': 'Password' }, '', { type: 'password' }),
        order: node('select', { 'aria-label': 'Order' }, 'Newest first', {
            type: 'select-one', options, selectedIndex: 0,
            get selectedOptions() { return [options[this.selectedIndex]]; },
        }),
    };
    s.document.querySelectorAll = selector => Object.values(rows).filter(e => selector === '*' || e.matches(selector));
    return rows;
}

test('rows, roles, links and selects are listed with what is needed to use them', async () => {
    const s = fixture(), rows = varied(s), tool = toolFor(s);
    await openOnly(s, tool);
    const { controls, links } = JSON.parse(await tool.run({ action: 'read', url }));
    assert.deepEqual(links, [['Next', '/mail/next']]);
    assert.deepEqual(controls.map(([, ...rest]) => rest), [
        ['TR', 'Ana Plan'], ['row', 'Ben Notes'], ['link', 'Details'], ['tab', 'Updates'], ['menuitem', 'Mark as read'],
        ['option', 'Message one'], ['A', 'Sent'],
        ['select-one', 'Order', { value: 'Newest first', options: ['Newest first', 'Oldest first', 'Same', 'Same'] }],
    ]);
    const id = label => controls.find(c => c[2] === label)?.[0] ?? '7';
    const use = (label, args = { action: 'click' }) => tool.run({ url, label, element: id(label), ...args });
    // What cannot work is refused before the user is asked.
    await assert.rejects(use('Next'), /Open its address/);
    await assert.rejects(use('Order', { action: 'fill', value: 'By size' }), /one of its options/);
    await assert.rejects(use('Order', { action: 'fill', value: 'Same' }), /Two of its options/);
    await assert.rejects(tool.run({ ...click, element: '99' }), /latest read/);
    assert.equal(tool.reasons.length, 2);
    for (const [name, label] of Object.entries({
        row: 'Ana Plan', roleRow: 'Ben Notes', roleLink: 'Details', tab: 'Updates', menu: 'Mark as read', item: 'Message one', folder: 'Sent',
    })) {
        await use(label);
        assert.equal(rows[name].clicks, 1, name);
        assert.equal(tool.reasons.at(-1), 'voxt-browser-action');
    }
    await use('Order', { action: 'fill', value: 'Oldest first' });
    assert.equal(rows.order.selectedIndex, 1);
    assert.equal(tool.reasons.length, 10, 'each action has its own approval');
});

test('a mailbox window lists its own folders but no address that leads out of it', async () => {
    const s = fixture(true);
    varied(s);
    await s.run({ action: 'open', url });
    // resume waits for the mailbox list, which this page has.
    s.document.querySelector = selector => selector.startsWith('a[') ? s.button : null;
    await s.browser.resume(origin);
    const page = await s.run({ action: 'read', url });
    assert.match(page, /"Sent"/);
    assert.doesNotMatch(page, /href|"Next"/);
});
