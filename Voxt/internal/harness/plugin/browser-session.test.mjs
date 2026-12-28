import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import test from 'node:test';
import { createContext, runInContext } from 'node:vm';
import { registerBrowser, taskBrowser } from './browser.mjs';

const origin = 'https://mail.example', url = origin + '/mail/#inbox';
const labels = { site: 'Site', active: 'Active', paused: 'Paused', outside: 'Outside' };
const click = { action: 'click', url, element: '1', label: 'Archive' };
const fresh = () => new AbortController().signal;

// Exercise the actual pipe, serialized page functions and marker without Chrome.
function fixture(visible = false) {
    const events = {}, calls = [], kills = [];
    const listen = (name, fn) => events[name] = fn;
    const element = () => ({
        style: {}, attachShadow: element,
        append(child) { child.isConnected = true; },
    });
    const button = {
        tagName: 'BUTTON', innerText: click.label, isConnected: true, clicks: 0,
        getClientRects: () => [1], getAttribute: () => null, closest: () => null,
        click() { this.clicks++; },
    };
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
        getComputedStyle: () => ({ visibility: 'visible' }),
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
    await tool.run({ action: 'open', url });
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
    await tool.run({ action: 'open', url });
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
    await tool.run({ action: 'open', url });
    const read = () => tool.run({ action: 'read', url });
    const first = await read();
    assert.equal(JSON.parse(first).text, 'Inbox');
    assert.equal(await read(), 'Page unchanged. Use the previous snapshot or stop.');
    s.document.body.innerText = 'New';
    assert.equal(JSON.parse(await read()).text, 'New');
    await tool.run(click);
    assert.equal(JSON.parse(await read()).text, 'New');
});

test('large snapshots say when text and controls were omitted', async () => {
    const s = fixture();
    s.document.body.innerText = 'x'.repeat(6000);
    s.document.querySelectorAll = selector => selector === 'video' ? [] : Array(100).fill(s.button);
    await s.run({ action: 'open', url });
    const snapshot = JSON.parse(await s.run({ action: 'read', url }));
    assert.equal(snapshot.text.length, 4096);
    assert.equal(snapshot.controls.length, 60);
    assert.equal(snapshot.truncated, true);
});
