import assert from 'node:assert/strict';
import test from 'node:test';
import { runInNewContext } from 'node:vm';
import { markTask } from './marker.mjs';

const origin = 'https://mail.example';
const labels = { site: '网站', paused: '已暂停', active: '操作中', outside: '授权范围外' };

function tab({ loading = false, site = origin } = {}) {
    const events = {}, watched = new Map(), timers = new Map();
    const listen = (name, fn) => { events[name] = fn; };
    const element = () => ({
        style: {},
        attachShadow() { return this.shadow = element(); },
        append(child) {
            this.child = child;
            child.isConnected = true;
        },
    });
    const root = element(), title = element();
    const head = { querySelector: (selector) => selector === 'title' ? title : null };
    const document = {
        hidden: true, hasFocus: () => false, addEventListener: listen, createElement: element,
        documentElement: loading ? null : root, head: loading ? null : head,
        title: '收件箱',
    };
    let notify;
    class MutationObserver {
        constructor(fn) { notify = fn; }
        observe(node, options) { watched.set(node, options); }
        disconnect() { watched.clear(); }
    }
    let now = 0;
    const world = {
        performance: { now: () => now },
        document, MutationObserver, location: { origin: site, protocol: 'https:' },
        addEventListener: listen,
        setTimeout(fn, delay) { timers.set(fn, delay); return fn; },
        clearTimeout(fn) { timers.delete(fn); },
    };
    world.window = world.top = world;
    runInNewContext('(' + markTask.toString() + ')(' + JSON.stringify(origin) + ',' + JSON.stringify(labels) + ')', world);
    function tick() {
        assert.equal(timers.size, 1);
        const [[fn, delay]] = timers;
        assert.ok(delay >= 500);
        now += delay;
        timers.delete(fn);
        fn();
    }
    return { advance: ms => now += ms, world, document, root, head, title, watched, events, timers, notify, tick };
}

test('parser startup, localized marker, delayed title repair and immediate takeover', () => {
    const { world, document, root, head, title, watched, events, notify, tick } = tab({ loading: true });
    document.documentElement = root;
    document.head = head;
    events.DOMContentLoaded();
    assert.equal(document.title, '[Voxt AI · 已暂停] 收件箱');
    assert.equal(root.child.shadow.child.child.textContent, 'Voxt AI · 已暂停 · 网站 ' + origin);
    assert.deepEqual([...watched.keys()], [document, root, head, title]);
    for (const node of [document, root, head]) assert.ok(!watched.get(node).subtree);
    assert.ok(watched.get(title).characterData);
    assert.equal(world.voxtBackground(true), true);
    document.title = '收件箱 (2)';
    for (let i = 0; i < 1000; i++) notify();
    assert.equal(document.title, '收件箱 (2)');
    tick();
    assert.equal(document.title, '[Voxt AI · 操作中] 收件箱 (2)');
    world.voxtControls = {};
    events.focus();
    assert.equal(world.voxtControls, undefined);
    assert.equal(world.voxtBackground(false), false);
    assert.equal(document.title, '[Voxt AI · 已暂停] 收件箱 (2)');
});

for (const interference of ['title', 'host']) {
    test('persistent ' + interference + ' changes exhaust retries and disable controls', () => {
        const { world, root, document, watched, notify, timers, tick } = tab();
        for (let i = 0; i < 6; i++) {
            assert.equal(world.voxtBackground(true), true);
            world.voxtControls = {};
            if (interference === 'title') document.title = '收件箱';
            else root.child.isConnected = false;
            notify();
            if (interference === 'host') assert.equal(world.voxtControls, undefined);
            tick();
        }
        assert.equal(watched.size, 0);
        assert.equal(timers.size, 0);
        assert.equal(world.voxtControls, undefined);
        assert.equal(world.voxtBackground(true), false);
        assert.match(root.child.shadow.child.child.textContent, /已暂停/);
    });
}

test('failed DOM repair shuts down and outside origins cannot start', () => {
    const outside = tab({ site: 'https://login.example' });
    assert.match(outside.document.title, /授权范围外/);
    assert.equal(outside.world.voxtBackground(true), false);
    const { world, document, notify, tick, watched } = tab();
    assert.equal(world.voxtBackground(true), true);
    world.voxtControls = {};
    Object.defineProperty(document, 'title', { value: '收件箱', writable: false });
    notify();
    tick();
    assert.equal(world.voxtControls, undefined);
    assert.equal(world.voxtBackground(true), false);
    assert.equal(watched.size, 0);
});

test('ordinary unread updates renew the repair budget without accumulating prefixes', () => {
    const { world, document, notify, tick, advance } = tab();
    assert.ok(world.voxtBackground(true));
    for (let count = 0; count < 20; count++) {
        advance(11000);
        document.title = '(1) ' + document.title;
        notify();
        tick();
        assert.equal(document.title.match(/Voxt AI/g).length, 1);
        assert.ok(world.voxtBackground(false));
    }
});
