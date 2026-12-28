import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import test from 'node:test';
import { createContext, runInContext } from 'node:vm';
import { mkdirSync, mkdtempSync, realpathSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { registerBrowser, taskBrowser, wait } from './browser.mjs';
import { actingAddress, actingLabel, showingAddress } from './browser-page.mjs';
import { pipeDriver } from './browser-pipe.mjs';

wait.ms = 5;
// No sign-in of the user's is looked at.
process.env.HOME = realpathSync(mkdtempSync(join(tmpdir(), 'voxt-browser-test-')));
process.on('exit', () => rmSync(process.env.HOME, { recursive: true, force: true }));

const origin = 'https://mail.example', url = origin + '/mail/#inbox';
const gmail = 'https://mail.google.com', inbox = gmail + '/mail/#inbox';
let base = url; // of the links in node()
const labels = { site: 'Site', active: 'Active', paused: 'Paused', outside: 'Outside' };
const click = { action: 'click', url, element: '1', label: 'Archive' };
// Enough of an element to run the real selectors: a tag, attributes, and what Chrome derives from them.
function node(tag, attrs = {}, text = '', more = {}) {
    const attr = name => attrs[name] ?? null;
    return {
        tagName: tag.toUpperCase(), innerText: text, isConnected: true, clicks: 0,
        ...(tag === 'a' && attrs.href ? (({ href, protocol, username, password }) => ({ href, protocol, username, password }))(new URL(attrs.href, base)) : {}),
        getClientRects: () => [1], getAttribute: attr, closest: () => null, dispatchEvent() {},
        matches: selectors => selectors.split(',').some(selector => {
            const [, name, tests] = /^([a-z]*)(.*)$/.exec(selector);
            return (!name || name === tag) && [...tests.matchAll(/\[([a-z-]+)(?:=([a-z]+))?\]/g)]
                .every(([, key, value]) => value ? attr(key) === value : attr(key) !== null);
        }),
        click() { this.clicks++; },
        ...more,
    };
}
const fresh = () => new AbortController().signal;

// Exercise the actual pipe, serialized page functions and marker without Chrome.
function fixture(visible = false, hosts = visible ? [] : undefined) {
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
        querySelector: selector => selector.startsWith('a[') || document.login || document.username && selector.includes('username') ? button : null,
        querySelectorAll: selector => selector === 'video' ? [] : [button],
    };
    const world = createContext({
        URL, origin, location: new URL(url), document, addEventListener: listen, clearTimeout,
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
        if (method === 'Browser.close' && state.quits) setTimeout(() => { child.exitCode = 0; child.emit('exit'); });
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
    state.browser = taskBrowser(pipeDriver(child, async () => { state.removed++; }, visible ? labels : undefined), visible, hosts);
    state.run = args => state.browser.run(args, fresh());
    return state;
}

async function ready(visible = true, url = origin + '/mail/#inbox') {
    const s = fixture(visible);
    await s.run({ action: 'open', url });
    if (visible) assert.match(await s.browser.resume(new URL(url)), /The user signed in\. Read \S+#inbox /);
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

// One line for the facts of a step, with what the app makes of a control.
function short(reason) {
    if (!reason.startsWith('voxt-facts:')) return reason;
    const { op, origin, account, stage, known, control: c } = JSON.parse(reason.slice(11));
    if (stage) return op + ' ' + stage + ' ' + origin;
    if (c) return op + ' ' + (c.secret ? 'secret' : c.submits ? 'submits' : c.acts ? 'acts' : c.harmless && (!account || c.sure) ? 'clear' : 'unclear');
    return op + ' ' + origin + (op === 'open' && known ? ' known' : '') + (op === 'read' && !known ? ' unchecked' : '');
}

function toolFor(s, turn = {}) {
    let tool;
    const reasons = [];
    const end = registerBrowser({
        effect() {}, tools: { register(t) { tool = t; } },
        waterfall(_, method, req) {
            reasons.push(short(req.reason));
            if (req.reason.startsWith('voxt-facts:')) s.facts?.(JSON.parse(req.reason.slice(11)));
            return s.approve?.({ ...req, reason: reasons.at(-1) }) ?? 'allowed-once';
        },
    }, x => x, x => x, async (visible, _labels, site) => { s.launched = { visible, site }; return s.browser; }, undefined, turn);
    return { end, reasons, run: (args, signal = fresh()) => tool.execute(args, {
        agent: { session: { header: {} } }, signal, callId: 'test',
    }) };
}

test('each step names its site, and crossing away and back during approval ends it', async () => {
    const s = fixture(), tool = toolFor(s);
    await openOnly(s, tool);
    await tool.run({ action: 'read', url });
    await tool.run(click);
    assert.deepEqual(tool.reasons, ['open ' + origin, 'read ' + origin, 'click acts']);
    s.approve = () => { s.navigate('https://outside.example/'); s.navigate(url); };
    await assert.rejects(tool.run({ action: 'read', url }), /changed during approval/);
    s.approve = undefined;
    await tool.run({ action: 'read', url });
    assert.equal(tool.reasons.at(-1), 'read ' + origin);
    assert.equal(s.script, undefined);
});

test('fields take only what they can hold, and say how', async () => {
    const s = fixture(), tool = toolFor(s);
    const fields = [['date', 'Departure'], ['number', 'Age'], ['range', 'Volume'], ['time', 'At']].map(([type, label]) => node('input', { 'aria-label': label }, '', { type, value: '' }));
    s.document.querySelectorAll = selector => selector === 'video' ? [] : fields;
    const fill = async (label, value) => {
        await tool.run({ action: 'open', url });
        return tool.run({ action: 'fill', url, label, value });
    };
    for (const [label, value] of [['Departure', '2027-01-31'], ['Age', '-4.5'], ['At', '09:30']]) assert.match(await fill(label, value), /Filled/, label);
    for (const [label, value, why] of [['Departure', '31/01/2027', /like 2027-01-31/], ['Age', 'four', /like 12\.5/], ['Volume', '3', /takes no text/]]) {
        const asked = tool.reasons.length;
        await assert.rejects(fill(label, value), why);
        assert.ok(!tool.reasons.slice(asked).some(reason => reason.startsWith('fill')), label);
    }
});

test('with an account a link that leads nowhere is not taken for a harmless one', async () => {
    const s = fixture(), tool = toolFor(s);
    for (const [href, sure] of [['#', false], ['#!', false], ['javascript:void go()', false], ['#inbox/2', true]]) {
        const link = node('a', { href }, 'Details');
        if (href.startsWith('javascript:')) Object.assign(link, { protocol: 'javascript:', hash: '' });
        else Object.assign(link, { href: url.split('#')[0] + href, hash: href === '#' ? '' : href });
        s.document.querySelectorAll = selector => selector === 'video' ? [] : [link];
        await tool.run({ action: 'open', url });
        let seen;
        s.facts = facts => { seen = facts.control ?? seen; };
        await tool.run({ action: 'click', url, label: 'Details', changes: 'no' });
        assert.deepEqual([seen.harmless, seen.sure], [true, sure], href);
    }
});

test('a page of another site is another place, and one opened before is known', async () => {
    const turn = {}, s = fixture(), tool = toolFor(s, turn), other = 'https://news.example/list?p=2';
    s.document.readyState = 'loading';
    await tool.run({ action: 'open', url });
    await tool.run({ action: 'read', url });
    assert.equal(tool.reasons.at(-1), 'read ' + origin + ' unchecked', 'it is still loading');
    s.document.readyState = 'complete';
    for (const [next, open] of [[other, ''], [url, ' known'], [origin + '/mail/2', '']]) {
        const before = tool.reasons.length;
        await tool.run({ action: 'open', url: next });
        assert.deepEqual(tool.reasons.slice(before), ['open ' + new URL(next).origin + open, 'read ' + new URL(next).origin]);
    }
});

test('an open does not go on to read a page that asks to sign in or cannot be checked', async () => {
    for (const situation of ['login', 'error', 'signin']) {
        const s = fixture(), tool = toolFor(s);
        const target = situation === 'signin' ? origin + '/signin' : url;
        if (situation === 'login') s.document.login = true;
        if (situation === 'error') s.fail = 'Page.getFrameTree';
        assert.match(await tool.run({ action: 'open', url: target }), /separately/);
        assert.deepEqual(tool.reasons, ['open ' + origin], situation);
    }
});

test('a made-up address on the open site is not said to be known', async () => {
    const turn = {}, s = fixture(), tool = toolFor(s, turn);
    await tool.run({ action: 'open', url });
    // It could carry what the task read in a file, which nothing here sees.
    await tool.run({ action: 'open', url: origin + '/mail/?q=what+the+file+says' });
    assert.equal(tool.reasons[2], 'open ' + origin);
});

test('a page that may ask to sign in is not read without a question of its own', async () => {
    const s = fixture(), tool = toolFor(s);
    s.document.username = true;
    assert.match(await tool.run({ action: 'open', url }), /separately/);
    await tool.run({ action: 'read', url });
    assert.deepEqual(tool.reasons, ['open ' + origin, 'read ' + origin + ' unchecked']);
    // The answer for an ordinary page does not cover the form that comes after it, also when the page is read again.
    s.document.username = false;
    s.approve = () => { s.document.username = true; };
    await assert.rejects(tool.run({ action: 'read', url }), /asks to sign in/);
    assert.equal(tool.reasons.at(-1), 'read ' + origin);
    s.document.username = false;
    s.approve = undefined;
    await tool.run({ action: 'read', url });
    setTimeout(() => { s.document.username = true; }, 5);
    await assert.rejects(tool.run({ action: 'read', url }), /asks to sign in/);
});

test('a page that sets its own address again keeps the step the user allowed', async () => {
    const s = await ready(false), tool = toolFor(s);
    await openOnly(s, tool);
    await tool.run({ action: 'read', url });
    s.approve = () => s.navigate(url, true);
    await tool.run(click);
    assert.equal(s.button.clicks, 1);
});

test('a browser that cannot tell where it is runs no approved step and is not waited for', async t => {
    const s = fixture(), tool = toolFor(s);
    await openOnly(s, tool);
    await tool.run({ action: 'read', url });
    s.fail = 'Page.getFrameTree';
    await assert.rejects(tool.run(click), /changed during approval/);
    assert.equal(s.button.clicks, 0);
    s.fail = undefined;
    s.hang = 'Page.getFrameTree';
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const asked = s.browser.where(fresh());
    t.mock.timers.tick(5000);
    assert.deepEqual(await asked, { version: -1 });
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
        // The new address still needs its own decision, for its own site.
        s.approve = () => 'rejected';
        await assert.rejects(tool.run({ action: 'read', url: to }), /declined/);
        s.approve = undefined;
        assert.equal(tool.reasons.at(-1), 'read ' + new URL(to).origin);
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

test('the address of a signed-in window is not reported while the user holds it or outside the site', async () => {
    const s = await ready(true, inbox);
    assert.ok(await s.browser.verify(new URL(inbox), fresh())); // a mailbox is a site like any other
    s.navigate(gmail + '/mail/#inbox/1', true);
    assert.match(await s.browser.moved(new URL(inbox), fresh()), /#inbox\/1 /);
    s.navigate(gmail + '/mail/#inbox?compose=new', true);
    assert.match(await s.browser.moved(new URL(inbox), fresh()), /compose=new /);
    s.windowState = 'normal';
    assert.equal(await s.browser.moved(new URL(inbox), fresh()), undefined);
    s.windowState = 'minimized';
    s.navigate(gmail + '/mail/?code=private', true);
    assert.doesNotMatch(await s.browser.moved(new URL(inbox), fresh()), /private/);
    s.navigate('https://outside.example/private');
    assert.doesNotMatch(await s.browser.moved(new URL(inbox), fresh()), /outside|private/);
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
    await assert.rejects(tool.run({ action: 'read', url }), /asks to sign in/);
    assert.equal(tool.reasons.at(-1), 'read ' + origin);
    assert.equal(s.world.voxtControls, undefined);
    s.approve = undefined;
    s.document.login = false;
    await tool.run({ action: 'read', url });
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

test('an address is known once a page listed it, the user wrote it or it was opened', async () => {
    const turn = {}, s = fixture(), tool = toolFor(s, turn);
    const listed = origin + '/mail/list?p=2';
    const links = [node('a', { href: '/mail/list?p=2' }, 'Next'), node('a', { href: 'https://outside.example/?p=2' }, 'Away')];
    s.document.querySelectorAll = selector => selector === 'video' ? [] : links;
    const reason = async address => {
        const asked = tool.reasons.length;
        await tool.run({ action: 'open', url: address }).catch(() => {});
        return tool.reasons[asked];
    };
    await openOnly(s, tool);
    assert.equal(await reason(listed + '#top'), 'open ' + origin, 'nothing was read yet');
    await tool.run({ action: 'open', url });
    await tool.run({ action: 'read', url });
    assert.equal(await reason(origin + '/mail/list?p=2&q=words'), 'open ' + origin);
    assert.equal(await reason(listed), 'open ' + origin + ' known');
    assert.equal(await reason('https://outside.example/?p=2'), 'open https://outside.example known');
    assert.equal(await reason('https://outside.example/?p=3'), 'open https://outside.example');
    turn.known.more({ words: '看看 https://named.example/a?b=1。' });
    assert.equal(await reason('https://named.example/a?b=1'), 'open https://named.example known');
    assert.equal(await reason('https://named.example/a?b=12'), 'open https://named.example');
    // After private reading a page's links tell where they lead, but not that they are harmless.
    turn.known.saw('com.apple.mail');
    links.push(node('a', { href: 'https://late.example/x' }, 'Late'));
    await tool.run({ action: 'open', url });
    await tool.run({ action: 'read', url });
    assert.equal(await reason('https://late.example/x'), 'open https://late.example');
});

test('an open returns its page under the read decision, and nothing when that cannot be asked', async () => {
    const s = fixture(), tool = toolFor(s);
    const page = JSON.parse(await tool.run({ action: 'open', url }));
    assert.equal(page.controls.length, 1);
    assert.deepEqual(tool.reasons, ['open ' + origin, 'read ' + origin]);
    assert.match(await tool.run({ action: 'open', url: origin + '/signin' }), /Read the requested URL separately/);
    assert.equal(tool.reasons.length, 3, 'a sign-in page is not offered');
    s.approve = () => tool.reasons.length < 5 ? 'allowed-once' : 'rejected';
    await assert.rejects(tool.run({ action: 'open', url }), /declined this step/);
    s.approve = undefined;
    await tool.run({ action: 'read', url }); // a refusal is about one step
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

test('a list that says it is longer than what is there makes the read incomplete', async () => {
    const s = fixture(), attr = attrs => ({ getAttribute: name => attrs[name] ?? null });
    const grid = (total, rows) => ({ ...attr({ 'aria-rowcount': String(total) }), querySelectorAll: () => Array(rows) });
    const items = (total, there) => {
        const list = { closest: () => list, querySelectorAll: () => all };
        const all = Array.from({ length: there }, () => ({ ...attr({ 'aria-setsize': String(total) }), parentElement: list }));
        return all;
    };
    await s.run({ action: 'open', url });
    for (const [grids, set, incomplete] of [[[], [], undefined], [[grid(20, 20)], [], undefined], [[grid(50, 20)], [], true], [[grid(-1, 20)], [], true], [[], items(3, 3), undefined], [[], items(9, 3), true]]) {
        s.document.querySelectorAll = selector => selector === 'video' ? [] : selector === '[aria-rowcount]' ? grids : selector === '[aria-setsize]' ? set : [s.button];
        assert.equal(JSON.parse(await s.run({ action: 'read', url })).incomplete, incomplete, JSON.stringify([grids.length, set.length]));
    }
});

test('a window that is put away may not draw all of a page, so its read is incomplete', async () => {
    assert.equal(JSON.parse((await ready(true)).browser.part(new URL(url), 1)).incomplete, true);
    assert.equal(JSON.parse((await ready(false)).browser.part(new URL(url), 1)).incomplete, undefined);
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
        broken: node('a', { href: '/broken' }, 'Broken', { href: 'http://[bad', protocol: ':' }),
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
        await use(label, { action: 'click', changes: 'yes' });
        assert.equal(rows[name].clicks, 1, name);
        assert.equal(tool.reasons.at(-1), name === 'menu' ? 'click acts' : 'click unclear', name);
    }
    await use('Order', { action: 'fill', value: 'Oldest first', changes: 'no' });
    assert.equal(rows.order.selectedIndex, 1);
    assert.equal(tool.reasons.length, 10, 'each action has its own approval');
});

test('a control goes by its id or its label, and a wrong pair is refused before a question', async () => {
    const s = fixture(), tool = toolFor(s), buttons = ['Next  page', 'Open', 'Open'].map(label => node('button', {}, label));
    s.document.querySelectorAll = selector => selector === 'video' ? [] : buttons;
    let card;
    const use = args => tool.run({ action: 'click', url, changes: 'no', ...args });
    await openOnly(s, tool);
    s.facts = facts => { card = facts.control?.label; };
    for (const args of [{ element: '1' }, { label: 'next page' }, { element: '1', label: ' NEXT page ' }]) {
        await tool.run({ action: 'read', url });
        await use(args);
        assert.equal(card, 'Next page', 'the card names what the page shows');
    }
    assert.equal(buttons[0].clicks, 3);
    await tool.run({ action: 'read', url });
    const asked = tool.reasons.length;
    await assert.rejects(use({ label: 'Open' }), /element of one: 2, 3/);
    await assert.rejects(use({ element: '1', label: 'Open' }), /Element 1 is "Next page" in the latest read, not "Open"/);
    await assert.rejects(use({ label: 'Close' }), /latest read/);
    await assert.rejects(use({}), /element id or the exact label/);
    assert.equal(tool.reasons.length, asked);
    // A send is a send, also when only its id is given.
    buttons[0].innerText = 'Send';
    await tool.run({ action: 'read', url });
    await assert.rejects(use({ element: '1' }), /Could not verify the sender/);
});

test('a control is told to Voxt by what the page shows, whichever way it is named', async () => {
    const s = fixture(), tool = toolFor(s), seen = [];
    s.document.querySelectorAll = selector => selector === 'video' ? [] : ['Less', 'More'].map(label => node('button', {}, label));
    await openOnly(s, tool);
    await tool.run({ action: 'read', url });
    s.facts = ({ control }) => seen.push(control.element + ' ' + control.label);
    s.approve = () => 'rejected';
    for (const args of [{ element: '2' }, { label: 'more' }, { element: '2', label: 'More' }])
        await assert.rejects(tool.run({ action: 'click', url, changes: 'yes', ...args }), /The user declined/);
    assert.deepEqual(seen, ['2 More', '2 More', '2 More']);
    s.approve = undefined;
    tool.end();
});

test('a signed-in window lists no address that leads out of its site', async () => {
    base = inbox;
    const s = fixture(true);
    varied(s);
    base = url;
    const all = s.document.querySelectorAll;
    s.document.querySelectorAll = selector => selector === 'video' ? [] : [...all(selector), node('a', { href: 'https://other.example/reset/private' }, 'Reset'), node('a', { href: '/mail/?%63ode=private' }, 'Continue')];
    await s.run({ action: 'open', url: inbox });
    await s.browser.resume(new URL(inbox));
    const page = await s.run({ action: 'read', url: inbox });
    assert.match(page, /"Sent"/);
    assert.match(page, /\["Next","\/mail\/next"\]/);
    assert.doesNotMatch(page, /other\.example|private/);
});

test('in a signed-in mailbox only a control that is recognised goes with the site', async () => {
    const mail = 'https://outlook.live.com/mail/', act = 'click clear', ask = 'click unclear', acts = 'click acts';
    const s = fixture(true), tool = toolFor(s);
    await tool.run({ action: 'sign_in', url: mail });
    const inForm = (selector) => selector === 'form' ? { method: 'post', querySelector: () => ({}), querySelectorAll: () => [] } : null;
    const message = node('div', { role: 'option' }, 'Bank Please confirm your order and update your address before Friday, or reply to this message');
    for (const [target, changes, want] of [
        // Gmail: the whole list is in a form, and a part of each row opens it.
        [Object.assign(node('tr', { role: 'row', tabindex: '0' }, message.innerText), { closest: inForm }), 'no', act],
        [Object.assign(node('div', { role: 'link' }, message.innerText), { closest: (s) => s === 'tr,[role=row]' ? {} : inForm(s) }), 'no', act],
        [Object.assign(node('div', { role: 'link' }, 'Delete'), { closest: (s) => s === 'tr,[role=row]' ? {} : inForm(s) }), 'no', acts],
        [Object.assign(node('div', { role: 'link' }, 'Go on'), { closest: inForm }), 'no', 'click submits'],
        [node('button', {}, '其他'), 'no', ask], [node('div', { role: 'tab' }, '其他'), 'no', act], [message, 'no', act], [message, 'yes', ask],
        [node('div', { role: 'option' }, 'Delete all'), 'no', acts], // short enough to be a command
        [Object.assign(node('div', { role: 'option' }, message.innerText), { title: 'Delete all' }), 'no', acts],
        [Object.assign(node('button', { role: 'option' }, 'Continue'), { type: 'submit', form: { method: 'post', querySelector: () => ({}), querySelectorAll: () => [] } }), 'no', 'click submits'],
        ...['Send', 'Archive', '存档', '答复', '删除', 'Move to', '标记为已读', 'Report junk'].map(label => [node('button', {}, label), 'no', acts]),
        [node('div', { role: 'checkbox' }, 'Not starred'), 'no', acts],
    ]) {
        s.document.querySelectorAll = selector => selector === 'video' ? [] : [target];
        s.world.URL = URL;
        await tool.run({ action: 'read', url: mail });
        assert.equal(tool.reasons.at(-1), 'read https://outlook.live.com');
        const click = tool.run({ action: 'click', url: mail, element: '1', label: target.innerText, changes });
        if (target.innerText === 'Send') {
            await assert.rejects(click, /Could not verify the sender/);
            continue;
        }
        await click;
        assert.equal(tool.reasons.at(-1), want, target.innerText + changes);
    }
    tool.end();
});

test('the choice for a site covers what only finds or shows something, and the rest asks', async () => {
    const s = await ready(false), tool = toolFor(s);
    await openOnly(s, tool);
    const form = (method, field, action = '/list', texts = [node('input', { 'aria-label': 'Search' })]) =>
        ({ method, action, querySelector: () => field, querySelectorAll: () => texts, getAttribute: () => null });
    const address = node('input', { 'aria-label': 'Street' });
    const list = (label, ...options) => {
        const e = input('select-one', { 'aria-label': label });
        e.tagName = 'SELECT';
        e.options = options.map((text, index) => ({ text, label: text, value: text, index }));
        return Object.assign(e, { selectedOptions: [e.options[0]] });
    };
    const submit = (label, form) => Object.assign(node('button', {}, label), { type: 'submit', form, hasAttribute: () => false });
    const input = (type, attrs = {}) => Object.assign(node('input', { 'aria-label': 'Field', ...attrs }), { type, value: '' });
    const picked = (type, button, label = 'Medium', attrs = {}) =>
        Object.assign(input(type, { type, 'aria-label': label, ...attrs }), { form: { ...form('post', {}), elements: [button] }, closest: () => null });
    const act = 'clear', ask = 'unclear', acts = 'acts', submits = 'submits';
    for (const [target, args, want] of [
        [node('button', {}, 'Next page'), { changes: 'no' }, act],
        [node('button', {}, 'Next page'), { changes: 'yes' }, ask],
        [node('button', {}, 'Delete project'), { changes: 'no' }, acts],
        [node('button', {}, '', { querySelector: selector => selector === 'img[alt]' ? { alt: 'Delete account' } : null }), { changes: 'no', label: 'Delete account' }, acts],
        [node('button', {}, '', { querySelector: selector => selector === 'svg title' ? { textContent: 'Buy now' } : null }), { changes: 'no', label: 'Buy now' }, acts],
        [node('div', { role: 'option' }, '', { querySelector: selector => selector === 'img[alt]' ? { alt: 'Archive' } : null }), { changes: 'no', label: 'Archive' }, acts],
        [node('button', { 'aria-label': 'More' }, '提交订单'), { changes: 'no' }, acts],
        [node('button', { role: 'switch' }, 'Dark'), { changes: 'no' }, ask],
        [submit('Search', form('get', null)), { changes: 'no' }, act],
        [submit('Search', form('post', null)), { changes: 'no' }, submits],
        [submit('Search', form('get', null, 'https://other.example/')), { changes: 'no' }, submits],
        [submit('Search', form('get', null, '/orders/5/cancel')), { changes: 'no' }, submits],
        [submit('Continue', form('get', null, '/list', [Object.assign(node('input'), { name: 'research' })])), { changes: 'no' }, submits],
        [submit('Search', form('get', null, node('input', { name: 'action' }))), { changes: 'no' }, submits], // a field hides the address
        [submit('Go', form('get', {})), { changes: 'no' }, submits], // the form also has a text area or an address
        [submit('Go', form('get', null)), { changes: 'no' }, act], // its one field is a search
        [submit('Continue', form('get', null, '/list', [])), { changes: 'no' }, submits],
        [submit('Continue', form('get', null, '/list', [address, address])), { changes: 'no' }, submits],
        [Object.assign(submit('Continue', form('post', null, '/list', [address])), { type: 'button' }), { changes: 'no' }, submits],
        [Object.assign(input('checkbox', { type: 'checkbox' }), { getAttribute: () => null, labels: [{ innerText: 'Delete my files' }] }), { changes: 'no' }, acts],
        [Object.assign(input('radio', { type: 'radio' }), { form: form('post', {}), closest: () => null }), { changes: 'no' }, act],
        // A form with a button of its own waits for it, whatever the model said.
        [picked('radio', { type: 'submit' }), { changes: 'yes' }, act],
        [picked('checkbox', { type: 'submit' }), { changes: 'yes' }, act],
        [picked('checkbox', { type: 'submit' }, 'Delete my files'), { changes: 'yes' }, acts],
        [picked('checkbox', { type: 'submit' }, 'Dark', { onchange: 'this.form.submit()' }), { changes: 'yes' }, ask],
        [picked('checkbox', { type: 'button' }), { changes: 'yes' }, ask],
        // A button without a type says submit, and has no form here.
        [Object.assign(node('button', {}, 'Columns'), { type: 'submit', form: null }), { changes: 'no' }, act],
        [Object.assign(node('button', {}, 'Envoyer'), { type: 'button', closest: selector => selector.includes('dialog') ? form(undefined, {}) : null }), { changes: 'no' }, submits],
        [list('Sort by', 'Newest', 'Oldest'), { action: 'fill', value: 'Oldest', changes: 'no' }, act],
        [list('Sort by', 'Newest', 'Oldest'), { action: 'fill', value: 'Oldest', changes: 'yes' }, ask],
        [list('With selected', 'Choose', 'Delete selected'), { action: 'fill', value: 'Delete selected', changes: 'no' }, acts],
        [input('text'), { action: 'fill', value: 'lamp' }, act],
        [input('email'), { action: 'fill', value: 'a@example.invalid' }, act],
        [input('text', { 'aria-label': 'Card number' }), { action: 'fill', value: '4242' }, 'secret'],
        [input('text', { 'aria-label': '身份证号' }), { action: 'fill', value: '1' }, 'secret'],
    ]) {
        s.document.querySelectorAll = selector => selector === 'video' ? [] : [target];
        s.world.URL = URL;
        await tool.run({ action: 'read', url });
        const label = target.getAttribute('aria-label') || target.labels?.[0].innerText || target.innerText;
        await tool.run({ action: 'click', url, element: '1', label, ...args });
        assert.equal(tool.reasons.at(-1), (args.action ?? 'click') + ' ' + want, label + JSON.stringify(args));
    }
    // The model did not say what a step does. It is told so, and the user is not asked.
    for (const [target, args] of [[node('button', {}, 'Next page'), {}], [list('Sort by', 'Newest', 'Oldest'), { action: 'fill', value: 'Oldest' }]]) {
        s.document.querySelectorAll = selector => selector === 'video' ? [] : [target];
        await tool.run({ action: 'read', url });
        const label = JSON.parse(s.browser.whole()).controls[0].label;
        const asked = tool.reasons.length, step = { action: 'click', url, element: '1', label, ...args };
        await assert.rejects(tool.run(step), /Say in changes/);
        assert.equal(tool.reasons.length, asked);
        await tool.run({ ...step, changes: 'no' });
        assert.equal(tool.reasons.at(-1), step.action + ' clear');
    }
    // What a button does is checked again at the click.
    const button = submit('Search', form('get', null));
    s.document.querySelectorAll = selector => selector === 'video' ? [] : [button];
    await tool.run({ action: 'read', url });
    s.approve = () => { button.form = form('post', null); };
    await assert.rejects(tool.run({ action: 'click', url, element: '1', label: 'Search', changes: 'no' }), /changed/);
    assert.equal(button.clicks, 0);
});

test('any site can ask the user to sign in, and an account on another site needs its own approval', async () => {
    const app = 'https://app.example/board', moved = 'https://personal.example/board/0/?state=private';
    const start = () => {
        const s = fixture(true), tool = toolFor(s);
        s.world.document.body.innerText = 'Board';
        return { s, tool };
    };
    const { s, tool } = start();
    let asked = 0;
    s.approve = ({ reason }) => {
        if (reason.startsWith('sign_in ask')) s.redirect = 'https://login.example/start';
        // The user says it too early once. The window stays.
        if (reason.startsWith('sign_in done')) assert.equal(s.world.location.href, s.redirect);
        if (reason.startsWith('sign_in again') && ++asked) { s.redirect = undefined; s.navigate(moved); }
    };

    const ready = await tool.run({ action: 'sign_in', url: app });
    assert.deepEqual(tool.reasons, ['sign_in ask https://app.example', 'sign_in done https://login.example', 'sign_in again https://login.example']);
    assert.match(ready, /Read https:\/\/personal\.example\/board\/0\/ /);
    assert.doesNotMatch(ready, /private/);
    assert.match(s.script, /"https:\/\/personal\.example"/); // the badge names the new site
    const page = 'https://personal.example/board/0/';
    await assert.rejects(tool.run({ action: 'read', url: app }), /now at/);
    await tool.run({ action: 'read', url: page });
    assert.equal(tool.reasons.at(-1), 'read https://personal.example');
    await tool.run({ action: 'open', url: 'https://personal.example/board/1' });
    assert.equal(tool.reasons.at(-2), 'open https://personal.example'); // with an account, an address that no page listed asks
    assert.equal(tool.reasons.at(-1), 'read https://personal.example');
    s.windowState = 'normal'; // the user works in the window
    wait.user = 0;
    const count = tool.reasons.length;
    await assert.rejects(tool.run({ action: 'open', url: 'https://personal.example/board/2' }), /paused/);
    assert.equal(tool.reasons.length, count); // a step that cannot run does not ask
    wait.user = 60000;
    setTimeout(() => { s.windowState = 'minimized'; }, 50);
    await tool.run({ action: 'read', url: 'https://personal.example/board/1' });
    assert.equal(tool.reasons.length, count + 1);
    assert.equal(tool.reasons.at(-1), 'read https://personal.example'); // the site's choice still covers it
    await assert.rejects(tool.run({ action: 'open', url: 'https://other.example/' }), /only opens pages of https:\/\/personal\.example/);
    s.hang = 'Browser.getWindowForTarget'; // Chrome no longer answers, and the user stops the task
    const stop = new AbortController();
    setTimeout(() => stop.abort(), 20);
    await assert.rejects(tool.run({ action: 'read', url: 'https://personal.example/board/1' }, stop.signal));
    tool.end();

    const refused = start();
    refused.s.approve = () => 'rejected';
    await assert.rejects(refused.tool.run({ action: 'sign_in', url: app }), /declined/);
    refused.s.approve = undefined;
    // The browser itself was not refused: the next step gets as far as the fake window.
    await assert.rejects(refused.tool.run({ action: 'open', url: app }), /Outside the approved session/);
    await assert.rejects(start().tool.run({ action: 'sign_in', url: 'http://app.example/' }), /HTTPS/);
    for (const bad of ['https://app.example/unsubscribe', 'https://app.example/orders/5/cancel', 'https://app.example/#/orders/5/cancel', 'https://app.example/?a=1', 'https://\u0430pp.example/'])
        await assert.rejects(start().tool.run({ action: 'sign_in', url: bad }), /plain address|Write the address/);
    await assert.rejects(start().tool.run({ action: 'sign_in', url: app, changes: 'no' }), /Only click and fill/);
});

test('a second sign-in on a site has an identity of its own', async () => {
    const turn = { remembered: new Set() }, first = fixture(true), again = fixture(true), app = 'https://app.example/', accounts = [];
    let now = first;
    const tool = toolFor({ facts: ({ op, account }) => op === 'sign_in' && accounts.push(account), get browser() { return now.browser; }, approve: s => now.approve?.(s) }, turn);
    first.quits = true;
    await tool.run({ action: 'sign_in', url: app });
    now = again;
    again.approve = ({ reason }) => { if (reason.startsWith('sign_in ask')) turn.remembered.add('undefined test'); };
    await tool.run({ action: 'sign_in', url: app });
    assert.notEqual(accounts[2], accounts[0]);
    assert.equal(accounts[2], 'once:' + accounts[3], 'Voxt knows the sign-in it was asked to keep');
    assert.equal(turn.known.only('https://other.example '), false, 'where it ended can tell something');
    tool.end();
});

test('a sign-in ends on account hosts and past login pages, and keeps its codes from the model', async () => {
    const sign = async (url, arrive) => {
        const s = fixture(true), tool = toolFor(s);
        s.approve = ({ reason }) => { if (reason.startsWith('sign_in done')) arrive(s); };
        return [await tool.run({ action: 'sign_in', url }), tool.reasons.length];
    };
    assert.match((await sign('https://account.example/services', () => {}))[0], /Read https:\/\/account\.example\/services /);
    // The login page the model named would show its form again.
    assert.match((await sign('https://news.example/login', s => s.navigate('https://news.example/today')))[0], /Read https:\/\/news\.example\/today /);
    const [said] = await sign('https://code.example/', s => { s.redirect = 'https://code.example/?%63ode=private'; });
    assert.match(said, /holds sign-in data\. Open https:\/\/code\.example\/ instead/);
    assert.doesNotMatch(said, /private/);
});

test('in a signed-in window a harmless label and the word of the model are not enough', async () => {
    const at = 'https://shop.example/orders', act = true, ask = false;
    const button = (label, attrs = {}, more) => node('button', attrs, label, more);
    const link = (hash) => node('a', { href: at + hash }, 'Details', { hash });
    const form = (elements, attrs = {}) => ({ method: 'post', elements, querySelector: () => null, querySelectorAll: () => [], getAttribute: name => attrs[name] ?? null });
    const send = { type: 'submit' }, tick = (form, attrs) => node('input', { type: 'checkbox', 'aria-label': 'Gift wrap', ...attrs }, '', { type: 'checkbox', form, parentElement: attrs?.parentElement });
    const query = node('input', { type: 'search' }, '', { type: 'search', name: 'q' });
    const find = { ...form([]), method: 'get', action: at, querySelectorAll: () => [query] };
    const list = (label, form) => {
        const e = node('select', { 'aria-label': label }, '', { type: 'select-one', form, value: '' });
        e.options = ['Newest', 'Oldest'].map((text, index) => ({ text, label: text, value: text, index }));
        return Object.assign(e, { selectedOptions: [e.options[0]] });
    };
    const pick = { action: 'fill', value: 'Oldest' };
    // Each: the control, what the user is asked where they are signed in, and where they are not.
    const cases = [
        [button('Open'), ask, act], [node('div', { role: 'button' }, 'View'), ask, act], [button('Start'), ask, act], [button('Close'), ask, act], [button('关闭'), ask, act],
        [button('✓'), ask, act], [button('Open', { 'aria-label': 'Next page' }), ask, act], [button('Load more and go'), ask, act], [button('Open', {}, { type: 'button', form: form([]) }), ask, act],
        [button('Next page'), act, act], [button('Load more'), act, act], [button('Next →'), act, act], [button('下一页'), act, act], [button('加载更多'), act, act],
        [button('Details', { 'aria-expanded': 'false' }), act, act], [button('Shipped', { role: 'tab' }), act, act], [button('Options', { 'aria-haspopup': 'menu' }), act, act],
        [node('tr', { role: 'row' }, 'Alice Lunch on Friday', { cursor: 'pointer' }), act, act], [node('div', { role: 'option' }, 'Done'), ask, act],
        [link('#detail'), act, act], [link('#'), ask, act],
        [node('textarea', { 'aria-label': 'Notes' }, '', { type: 'textarea', value: '' }), act, act, { action: 'fill', value: 'Hello' }], [link('#/orders/5/cancel'), ask, act],
        [link('#/%E8%AE%A2%E5%8D%95/42/%E5%88%A0%E9%99%A4'), ask, act], [link('#/orders/5/%63ancel'), ask, act], [link('#100%'), ask, act],
        [node('input', { type: 'button', title: 'Next page' }, '', { type: 'button', value: 'Open', title: 'Next page' }), ask, act],
        [node('input', { type: 'button' }, '', { type: 'button', value: 'Next page' }), act, act], [button('Search'), act, act], [button('搜索'), act, act],
        [button('Open', {}, { type: 'button', form: find, hasAttribute: () => false }), ask, act], [button('Search', {}, { type: 'button', form: find, hasAttribute: () => false }), act, act],
        [node('div', { role: 'option' }, 'Done', { id: 'react-select-order-status-option-number-0' }), ask, act],
        [tick(form([send]), { parentElement: node('fieldset', { onchange: 'this.form.requestSubmit()' }) }), ask, act],
        [tick(null), ask, act], [tick(form([send])), act, act], [tick(form([])), ask, act], [tick(form([send]), { onchange: 'save()' }), ask, act], [tick(form([send], { onchange: 'save()' })), ask, act],
        [node('div', { role: 'checkbox' }, 'Gift wrap'), ask, act],
        [list('Sort by', null), act, act, pick], [list('Status', null), ask, act, pick], [list('Who can view my profile?', null), ask, act, pick], [list('显示我的手机号', null), ask, act, pick], [list('Filter by status', null), act, act, pick], [list('Status', form([send])), act, act, pick],
    ];
    for (const signedIn of [true, false]) {
        const s = fixture(signedIn), tool = toolFor(s);
        s.world.origin = 'https://shop.example';
        s.world.URL = URL;
        await tool.run({ action: signedIn ? 'sign_in' : 'open', url: at });
        for (const [target, there, elsewhere, more] of cases) {
            s.document.querySelectorAll = selector => selector === 'video' ? [] : [target];
            await tool.run({ action: 'read', url: at });
            const label = target.getAttribute('aria-label') || target.innerText || target.value;
            await tool.run({ action: 'click', url: at, element: '1', label, changes: 'no', ...more });
            assert.equal(tool.reasons.at(-1).endsWith(' clear'), signedIn ? there : elsewhere, `${label} ${target.tagName} ${signedIn}`);
        }
        if (signedIn) {
            // The kind is checked again at the click.
            const late = { 'aria-expanded': 'false' }, target = button('Open', late);
            s.document.querySelectorAll = selector => selector === 'video' ? [] : [target];
            await tool.run({ action: 'read', url: at });
            s.approve = () => { delete late['aria-expanded']; };
            await assert.rejects(tool.run({ action: 'click', url: at, element: '1', label: 'Open', changes: 'no' }), /changed/);
            assert.equal(target.clicks, 0);
        }
        tool.end();
    }
});

test('in a signed-in window a link that changes something is not covered by the site', async () => {
    const turn = {}, s = fixture(true), tool = toolFor(s, turn), at = 'https://shop.example/orders';
    s.document.querySelectorAll = selector => selector === 'video' ? [] : [
        node('a', { href: 'https://shop.example/orders/5/cancel' }, 'Continue'),
        node('a', { href: 'https://shop.example/removeItem/7' }, 'Next'),
        node('a', { href: 'https://shop.example/orders/5' }, 'Details'),
        node('a', { href: 'https://shop.example/orders/5/run', 'aria-label': 'More' }, 'Cancel order'),
    ];
    s.world.origin = 'https://shop.example';
    turn.known.more({ words: 'What does https://shop.example/orders/5/cancel do?' }); // a question is no order
    await tool.run({ action: 'sign_in', url: at });
    await tool.run({ action: 'read', url: at });
    for (const [path, reason] of [['/orders/5/cancel', ''], ['/removeItem/7', ''], ['/orders/5/run', ''], ['/orders/5', ' known']]) {
        s.approve = undefined;
        const before = tool.reasons.length;
        await tool.run({ action: 'open', url: 'https://shop.example' + path });
        assert.equal(tool.reasons[before], 'open https://shop.example' + reason);
        await tool.run({ action: 'open', url: at });
    }
});

test('reading an unchanged page again waits for it, and an open is never repeated', async () => {
    const s = fixture(), tool = toolFor(s);
    await tool.run({ action: 'open', url });
    const opens = () => s.calls.filter(method => method === 'Page.navigate').length;
    await tool.run({ action: 'open', url });
    assert.equal(opens(), 2);
    setTimeout(() => { s.document.body.innerText = 'Loaded'; }, 10);
    assert.equal(JSON.parse(await tool.run({ action: 'read', url })).text, 'Loaded');
    assert.equal(opens(), 2);
});

test('a saved sign-in opens without a window, and only its own site with its own content is known', async t => {
    const folder = join(process.env.HOME, 'Library/Application Support/Voxt/TaskBrowser/mail.example');
    mkdirSync(folder, { recursive: true, mode: 0o700 });
    t.after(() => rmSync(folder, { recursive: true }));
    writeFileSync(join(folder, 'voxt-site.json'), '{"id":"saved-id","hosts":["mail.example","mail2.example"]}');
    const turn = {}, s = fixture(false, ['mail.example', 'mail2.example']), tool = toolFor(s, turn), cards = [];
    s.facts = facts => cards.push(facts);
    assert.match(await tool.run({ action: 'sign_in', url: origin + '/' }), /saved a sign-in.*Open https:\/\/mail\.example\/ /);
    assert.deepEqual(tool.reasons, [], 'nothing to ask');
    const field = Object.assign(node('input', { 'aria-label': 'Search' }), { type: 'text', value: '' });
    const letter = node('a', { href: 'https://evil.example/?a=1' }, 'Offer'), own = node('a', { href: '/mail/2' }, 'Second');
    s.document.querySelectorAll = selector => selector === 'video' ? [] : [field, letter, own];
    const page = JSON.parse(await tool.run({ action: 'open', url }));
    assert.deepEqual([s.launched.visible, s.launched.site.id, s.launched.site.name], [false, 'saved-id', 'mail.example']);
    assert.deepEqual(page.links, [['Second', '/mail/2']], 'a letter can lead anywhere');
    assert.deepEqual([cards[0].account, cards[0].known], ['saved-id', false]);
    const last = async args => { await tool.run(args).catch(() => {}); return cards.at(-1); };
    // The private content came from this account alone.
    const fill = { action: 'fill', url, element: '1', value: 'words of the letter' };
    const filled = await last(fill);
    assert.deepEqual([filled.op, filled.known, filled.control.sure], ['fill', true, true]);
    const asked = async url => { const n = cards.length; await tool.run({ action: 'open', url }).catch(() => {}); return cards[n]; };
    assert.equal((await asked(origin + '/mail/2')).known, true, 'the page listed it');
    assert.equal((await asked(origin + '/mail/?q=made+up')).known, true, 'a search on a page that was read');
    assert.equal((await asked(origin + '/mail/?to=made+up')).known, false);
    assert.equal((await asked(origin + '/new?q=made+up')).known, false, 'no page it read');
    assert.deepEqual([(await asked('https://mail2.example/')).account, s.calls.includes('Browser.close')], ['saved-id', false], 'the same profile');
    // The address that a page with the account moved to counts as read, before the model gets it.
    const next = fixture(false, ['mail.example', 'mail2.example']), told = {}, again = toolFor(next, told);
    next.redirect = 'https://mail2.example/users/ana';
    assert.match(await again.run({ action: 'open', url }), /users\/ana/);
    assert.deepEqual(['https://mail2.example saved-id', url].map(told.known.only), [true, false]);
    s.quits = true;
    const away = await asked('https://news.example/?q=words');
    assert.deepEqual([away.account, away.known], ['', false]);
    assert.ok(s.calls.includes('Browser.close'), 'another site never sees the account');
});

test('after private reading elsewhere, what the model wrote is not said to be harmless', async () => {
    const turn = {}, s = fixture(), tool = toolFor(s, turn);
    let known;
    s.facts = facts => { known = facts.known; };
    const field = Object.assign(node('input', { 'aria-label': 'Search' }), { type: 'text', value: '' });
    s.document.querySelectorAll = selector => selector === 'video' ? [] : [field];
    await openOnly(s, tool);
    const fill = async value => {
        await tool.run({ action: 'read', url });
        await tool.run({ action: 'fill', url, element: '1', value });
        return known;
    };
    assert.equal(await fill('lamp'), true);
    turn.known.saw('https://bank.example saved-bank');
    assert.equal(await fill('balance 1200'), false);
    turn.known.more({ words: 'Search for a red lamp' });
    assert.equal(await fill('red lamp'), true);
});

test('an address acts by its verbs, not by the name of what it shows', () => {
    for (const [path, acts] of [
        ['/post/123', false], ['/forms/post', false], ['/book/9/comment/2', false], ['/?action=post', true], ['/post/123/delete', true],
        ['/post-message', true], ['/#/post/1/publish', true], ['/unsubscribe', true], ['/cancelOrder', true],
    ]) assert.equal(actingAddress(new URL('https://a.example' + path)), acts, path);
});

test('a link acts by what it says, but a few words in a long title do not count', () => {
    for (const [label, acts] of [
        ['Cancel order', true], ['Yes, delete', true], ['取消订阅', true], ['Cancel my subscription to the weekly newsletter now', true],
        ['[Fix][Voxt] Resample system audio at the aggregate device live rate', false],
        ['Please click here to permanently delete your account and all saved data', true], ['如果你不想再收到我们每周发送的产品资讯和活动通知邮件，也不想收到任何优惠信息，可以在这里随时退订', true],
    ]) assert.equal(actingLabel(label, undefined), acts, label);
    // The title of a link counts by itself, however long its text is.
    assert.equal(actingLabel('Monthly newsletter preferences and offers', 'Monthly newsletter preferences and offers', 'Report'), true);
});

test('an address is only another view of its page if all of it says so', () => {
    for (const [path, shows] of [
        ['/mail/u/0/#inbox', true], ['/mail/u/0/#search/is%3Aunread', true], ['/mail/u/0/#search/is%3Astarred', true], ['/mail/u/0/#search/is%3Astarred+delete', false], ['/pulls?q=is%3Aopen&page=2', true],
        ['/mail/?view=cm&to=a@b.example', false], ['/vote?up=1', false], ['/list?q=x&go=1', false], ['/#compose?send=1', false], ['/#a%2Fdelete', false],
        ['/login', false], ['/cb#access_token=x', false], ['/list?q=unsubscribe', false],
        ['/url?q=https://evil.example/?d=x', false], ['/url?q=%2F%2Fevil.example', false], ['/url?q=%252F%252Fevil.example', false],
    ]) assert.equal(showingAddress(new URL('https://a.example' + path)), shows, path);
});
