import assert from 'node:assert/strict';
import test from 'node:test';
import { findBrowser, registerBrowser } from './browser.mjs';

test('browser asks before launch and refuses invalid actions without starting Chrome', async () => {
    const decisions = [];
    let tool;
    registerBrowser(
        {
            effect() {},
            tools: {
                register(t) {
                    tool = t;
                },
            },
            async waterfall(scope, method, request) {
                assert.equal(method, 'approval/request');
                decisions.push(request);
                return 'rejected';
            },
        },
        (x) => x,
        (x) => x,
        async () => assert.fail('unexpected launch'),
        async () => ({ path: 'mock' }),
    );
    const exec = { agent: { session: { header: {} } }, callId: 'offline', signal: new AbortController().signal };
    const open = { url: 'https://example.invalid/', action: 'open', description: 'Test opening a page' };
    for (const url of ['file:///tmp/demo', 'javascript:alert(1)', 'https://name:password@example.invalid/']) {
        await assert.rejects(tool.execute({ ...open, url }, exec), /HTTP/);
    }
    await assert.rejects(tool.execute({ ...open, action: 'click' }, exec), /labeled/);
    await assert.rejects(tool.execute({ ...open, action: 'fill', element: '3', label: 'Text' }, exec), /Missing/);
    assert.equal(decisions.length, 0);
    await assert.rejects(tool.execute(open, exec), /declined/);
    assert.equal(decisions.length, 1);
    assert.equal(decisions[0].reason, 'voxt-browser-action');
    assert.equal(decisions[0].callId, 'offline');
    assert.equal(decisions[0].toolName, 'voxt_browser');
});

test('ending a task closes its private browser exactly once and invalidates the old page', async () => {
    let tool, closed = 0;
    const end = registerBrowser(
        {
            effect() {},
            tools: { register(t) { tool = t; } },
            waterfall: async () => 'allowed-once',
        },
        (x) => x,
        (x) => x,
        async () => ({ run: async () => 'Opened', close: () => closed++ }),
        async () => ({ path: 'mock' }),
    );
    const exec = { agent: { session: { header: {} } }, callId: 'open', signal: new AbortController().signal };
    const args = { url: 'https://example.invalid/', action: 'open', description: 'Open the test page' };
    assert.equal(await tool.execute(args, exec), 'Opened');
    end();
    end();
    assert.equal(closed, 1);
    await assert.rejects(tool.execute({ ...args, action: 'read' }, exec), /Open the task browser first/);
});

test('mailbox clicks review live drafts independently of button language', async () => {
    let tool, draft, reason;
    const browser = {
        preview: async () => draft,
        run: async (_, signal, review) => review || 'ok',
        close() {},
    };
    const end = registerBrowser({
        effect() {},
        tools: { register(t) { tool = t; } },
        async waterfall(scope, method, request) {
            reason = request.reason;
            return 'allowed-once';
        },
    }, x => x, x => x, async () => browser, async () => ({path:'mock'}));
    const exec = { agent: { session: { header: {} } }, callId: 'offline', signal: new AbortController().signal };
    for (const url of ['https://mail.google.com/', 'https://outlook.office.com/mail/']) {
        await tool.execute({ action: 'open', url }, exec);
        const click = label => tool.execute({ action: 'click', url, element: '1', label }, exec);
        draft = JSON.stringify({ from: 'a@example.invalid', to: 'test@example.invalid', body: 'test' });
        for (const label of ['傳送', '送信', 'Enviar', 'Send now', 'Send and archive', 'Schedule send', 'Envoyer']) {
            assert.match(await click(label), /Delivery unconfirmed/);
            await assert.rejects(click(label), /Do not send again/);
            assert.equal(reason, 'voxt-mail-send:' + draft);
            end();
            await tool.execute({ action: 'open', url }, exec);
        }
        draft = undefined;
        await assert.rejects(click('送信'), /verify the sender/);
        assert.equal(await click('Inbox'), 'ok');
        assert.equal(reason, 'voxt-browser-action');
    }
});

test('select the first available installed browser and its private mode', async () => {
    const paths = [
        '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
        '/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge',
        '/Applications/Safari.app/Contents/MacOS/Safari',
    ];
    for (let first = 0; first <= paths.length; first++) {
        const probes = [];
        const target = await findBrowser(async (path) => {
            probes.push(path);
            return paths.slice(first).includes(path);
        });
        assert.deepEqual(probes, paths.slice(0, first + 1));
        if (first === 2) {
            assert.deepEqual(target, { safari: true });
            continue;
        }
        assert.equal(target?.path, paths[first]);
        if (target) assert.equal(target.privateFlag, first === 1 ? '--inprivate' : '--incognito');
    }
});

test('detect on demand, offer setup once, and retry on a new turn without granting access', async () => {
    let tool, probes = 0;
    const requests = [];
    const edge = { path: 'mock Edge' };
    const finish = registerBrowser(
        {
            effect() {},
            tools: { register(t) { tool = t; } },
            waterfall: async (_, method, req) => {
                requests.push(req.reason);
                return 'allowed-once'; // Even a mistaken grant must not launch a missing browser.
            },
        },
        (x) => x,
        (x) => x,
        async (visible, target) => {
            assert.equal(visible, false);
            assert.equal(target, edge);
            return { run: async () => 'Opened', close() {} };
        },
        async () => (++probes === 1 ? undefined : edge),
    );
    const exec = { agent: { session: { header: {} } }, callId: '1', signal: new AbortController().signal };
    const args = { action: 'open', url: 'https://example.invalid/' };
    assert.equal(probes, 0);
    await assert.rejects(tool.execute(args, exec), /No compatible/);
    await assert.rejects(tool.execute(args, exec), /No compatible/);
    assert.deepEqual(requests, ['voxt-browser-missing']);
    finish();
    assert.equal(await tool.execute(args, exec), 'Opened');
    assert.equal(await tool.execute(args, exec), 'Opened');
    assert.equal(probes, 2);
    assert.deepEqual(requests, ['voxt-browser-missing', 'voxt-browser-action', 'voxt-browser-action']);
    finish();
});

test('Safari requests background opening for the approved URL and never attaches for further actions', async () => {
    const calls = [];
    let tool, allow = false;
    registerBrowser(
        {
            effect() {},
            tools: { register(t) { tool = t; } },
            waterfall: async (_, method, req) => {
                assert.equal(req.reason, 'voxt-browser-safari');
                return allow ? 'allowed-once' : 'rejected';
            },
        },
        (x) => x,
        (x) => x,
        async () => assert.fail('cannot start a private browser'),
        async () => ({ safari: true }),
        async (...call) => calls.push(call),
    );
    const controller = new AbortController();
    const exec = { agent: { session: { header: {} } }, callId: 'one', signal: controller.signal };
    const args = { action: 'open', url: 'https://example.invalid/path?q=demo#part' };
    await assert.rejects(tool.execute(args, exec), /declined/);
    assert.deepEqual(calls, []);
    allow = true;
    await assert.rejects(tool.execute({ ...args, url: 'file:///tmp/example' }, exec), /HTTP/);
    assert.match(await tool.execute(args, exec), /Safari.*in the background/);
    await assert.rejects(tool.execute({ ...args, action: 'read' }, exec), /Open the task browser first/);
    const signal = calls[0][2].signal;
    assert.equal(signal.aborted, false);
    controller.abort();
    assert.equal(signal.aborted, true);
    assert.deepEqual(calls, [
        ['/usr/bin/open', ['-g', '-a', '/Applications/Safari.app', args.url], { signal, timeout: 10000 }],
    ]);
});

test('ending a turn invalidates pending approvals and late browser launches', async () => {
    for (const stage of ['approval', 'safari', 'launch']) {
        const actions = [];
        let tool;
        const waiting = Promise.withResolvers();
        const release = Promise.withResolvers();
        const pause = async () => {
            waiting.resolve();
            await release.promise;
        };
        const end = registerBrowser(
            {
                effect() {},
                tools: { register(t) { tool = t; } },
                waterfall: async () => {
                    if (stage !== 'launch') await pause();
                    return 'allowed-once';
                },
            },
            (x) => x,
            (x) => x,
            async () => {
                actions.push('launch');
                if (stage === 'launch') await pause();
                return { run: async () => actions.push('navigate'), close: () => actions.push('close') };
            },
            async () => (stage === 'safari' ? { safari: true } : { path: 'mock' }),
            async () => actions.push('safari'),
        );
        const exec = { agent: { session: { header: {} } }, callId: 'open', signal: new AbortController().signal };
        const args = { action: 'open', url: 'https://example.invalid/' };
        const pending = tool.execute(args, exec);
        await waiting.promise;
        end();
        release.resolve();
        await assert.rejects(pending, { name: 'AbortError' });
        assert.deepEqual(actions, stage === 'launch' ? ['launch', 'close'] : []);
        await assert.rejects(tool.execute({ ...args, action: 'read' }, exec), /Open the task browser first/);
        await tool.execute(args, exec);
        assert.equal(actions.at(-1), stage === 'safari' ? 'safari' : 'navigate');
        end();
    }
});

test('personal Chrome opens only an approved HTTPS link without requesting activation', async () => {
    const calls = [];
    let tool, allow = false;
    registerBrowser({
        effect() {},
        tools: { register(t) { tool = t; } },
        waterfall: async (_, method, req) => {
            assert.equal(req.reason, 'voxt-browser-personal');
            return allow ? 'allowed-once' : 'rejected';
        },
    }, x => x, x => x, async () => assert.fail('no automated browser'),
    async () => findBrowser(async () => true), async (...args) => calls.push(args));
    const exec = { agent: { session: { header: {} } }, callId: '1', signal: new AbortController().signal };
    const args = { action: 'open_personal', url: 'https://www.youtube.com/watch?v=abcdefghijk' };
    await assert.rejects(tool.execute(args, exec), /declined/);
    allow = true;
    for (const url of ['file:///tmp/test', 'http://example.org/', 'https://user@example.org/'])
        await assert.rejects(tool.execute({ ...args, url }, exec));
    assert.deepEqual(calls, []);
    assert.match(await tool.execute(args, exec), /No access/);
    assert.deepEqual(calls[0].slice(0, 2), ['/usr/bin/open', ['-g', '-a', '/Applications/Google Chrome.app', args.url]]);
    await assert.rejects(tool.execute({ ...args, action: 'read' }, exec), /Open the task browser first/);
    assert.equal(calls.length, 1);
});
