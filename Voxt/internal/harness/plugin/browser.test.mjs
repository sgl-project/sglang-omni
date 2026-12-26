import assert from 'node:assert/strict';
import test from 'node:test';
import { registerBrowser } from './browser.mjs';

test('browser asks before launch and refuses invalid actions without starting Chrome', async () => {
    const decisions = [];
    let tool;
    const end = registerBrowser(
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
    await assert.rejects(tool.execute({ ...open, description: 'Try again' }, exec), /new user request/);
    await assert.rejects(tool.execute({ ...open, action: 'read' }, exec), /Open the task browser first/);
    assert.equal(decisions.length, 1);
    end();
    await assert.rejects(tool.execute(open, exec), /declined/);
    assert.equal(decisions.length, 2);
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
    const turn = {};
    let tool, draft, reason;
    const browser = {
        preview: async () => draft,
        run: async (_, signal, review) => review || 'ok',
        close() {},
    };
    registerBrowser({
        effect() {},
        tools: { register(t) { tool = t; } },
        async waterfall(scope, method, request) {
            reason = request.reason;
            return 'allowed-once';
        },
    }, x => x, x => x, async () => browser, undefined, turn);
    const exec = { agent: { session: { header: {} } }, callId: 'offline', signal: new AbortController().signal };
    for (const url of ['https://mail.google.com/', 'https://outlook.office.com/mail/']) {
        await tool.execute({ action: 'open', url }, exec);
        const click = label => tool.execute({ action: 'click', url, element: '1', label }, exec);
        draft = JSON.stringify({ from: 'sender@example.invalid', to: 'test@example.invalid', body: 'test' });
        for (const label of ['傳送', '送信', 'Enviar', 'Send now', 'Send and archive', 'Schedule send', 'Envoyer']) {
            turn.sendAttempted = false; // One approved click per user turn.
            assert.match(await click(label), /Delivery unconfirmed/);
            assert.equal(reason, 'voxt-mail-send:' + draft);
        }
        turn.sendAttempted = false;
        draft = undefined;
        await assert.rejects(click('送信'), /verify the sender/);
        assert.equal(await click('Inbox'), 'ok');
        assert.equal(reason, 'voxt-browser-action');
    }
});

test('ending a task invalidates an outstanding approval or launch', async () => {
    for (const stage of ['approval', 'launch']) {
        let tool, launched = 0, closed = 0;
        const end = registerBrowser({
            effect() {},
            tools: { register(t) { tool = t; } },
            async waterfall() {
                if (stage === 'approval') end();
                return 'allowed-once';
            },
        }, x => x, x => x, async () => {
            launched++;
            end();
            return { close() { closed++; }, run() { assert.fail('stale action'); } };
        });
        await assert.rejects(tool.execute({ action: 'open', url: 'https://example.invalid/' }, {
            agent: { session: { header: {} } }, callId: 'late', signal: new AbortController().signal,
        }), /closed/);
        assert.equal(launched, stage === 'approval' ? 0 : 1);
        assert.equal(closed, launched);
    }
});
