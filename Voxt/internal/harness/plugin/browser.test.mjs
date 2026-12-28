import assert from 'node:assert/strict';
import { mkdtempSync, realpathSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { program } from './computer.mjs';
import { registerBrowser } from './browser.mjs';

// Not the user's own task browser.
process.env.HOME = realpathSync(mkdtempSync(join(tmpdir(), 'voxt-browser-test-')));
process.on('exit', () => rmSync(process.env.HOME, { recursive: true, force: true }));

test('browser asks before launch and refuses invalid actions without starting Chrome', async () => {
    const decisions = [], turn = { stopped: false, whys: new Map() };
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
        undefined, undefined, turn,
    );
    const exec = { agent: { id: 'root', session: { header: {} } }, callId: 'offline', signal: new AbortController().signal };
    const open = { url: 'https://example.invalid/', action: 'open', description: 'Test opening a page' };
    for (const url of ['file:///tmp/demo', 'javascript:alert(1)', 'https://name:password@example.invalid/']) {
        await assert.rejects(tool.execute({ ...open, url }, exec), /HTTP/);
    }
    await assert.rejects(tool.execute({ ...open, action: 'click' }, exec), /exact label/);
    await assert.rejects(tool.execute({ ...open, action: 'fill', element: '3', label: 'Text' }, exec), /Missing/);
    assert.equal(decisions.length, 0);
    await assert.rejects(tool.execute(open, exec), /declined/);
    // A refusal is about that step: the app decides what the next one may do.
    turn.whys.set('root offline', 'Blocked by the user.');
    await assert.rejects(tool.execute({ ...open, url: open.url + '?other=1' }, exec), /^Error: Blocked by the user\.$/);
    await assert.rejects(tool.execute(open, exec), /declined/); // the reason counted once
    assert.equal(decisions.length, 3);
    assert.equal(turn.stopped, false);
    assert.ok(program({ action: 'read', app: 'org.example.Notes' }, undefined, turn));
    end();
    assert.deepEqual(JSON.parse(decisions[0].reason.slice('voxt-facts:'.length)), {
        op: 'open', origin: 'https://example.invalid', account: '', known: true,
    });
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

test('clicks review live drafts independently of button language and site', async () => {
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
            reason = JSON.parse(request.reason.slice('voxt-facts:'.length));
            return 'allowed-once';
        },
    }, x => x, x => x, async () => browser, undefined, turn);
    const exec = { agent: { session: { header: {} } }, callId: 'offline', signal: new AbortController().signal };
    for (const url of ['https://mail.google.com/', 'https://mail.example.org/']) {
        await tool.execute({ action: 'open', url }, exec);
        const click = label => tool.execute({ action: 'click', url, element: '1', label }, exec);
        draft = JSON.stringify({ from: 'sender@example.invalid', to: 'test@example.invalid', body: 'test' });
        for (const label of ['傳送', '送信', 'Enviar', 'Send now', 'Send and archive', 'Schedule send', 'Envoyer']) {
            turn.sendAttempted = false; // One approved click per user turn.
            assert.match(await click(label), /Delivery unconfirmed/);
            assert.deepEqual([reason.op, reason.mail], ['mail_send', { cc: '', bcc: '', subject: '', ...JSON.parse(draft) }]);
            turn.sendAttempted = false; // The model's word does not replace the review.
            await tool.execute({ action: 'click', url, element: '1', label, changes: 'no' }, exec);
            assert.deepEqual([reason.op, reason.mail], ['mail_send', { cc: '', bcc: '', subject: '', ...JSON.parse(draft) }]);
        }
        turn.sendAttempted = false;
        draft = undefined;
        await assert.rejects(click('送信'), /verify the sender/);
        assert.equal(await click('Inbox'), 'ok');
        assert.equal(reason.op, 'click');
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

test('approval errors, unavailable Chrome and failed mailbox handoff stop both tools until a new turn', async () => {
    for (const stage of ['approval', 'launch', 'resume']) {
        const turn = {};
        let tool, asks = 0;
        const url = 'https://mail.google.com/';
        const end = registerBrowser({
            effect() {},
            tools: { register(t) { tool = t; } },
            async waterfall() {
                asks++;
                if (stage === 'approval') throw Error('Approval unavailable');
                return 'allowed-once';
            },
        }, x => x, x => x, async () => {
            if (stage === 'launch') throw Error('No Chrome');
            return {
                run: async args => 'Opened',
                resume: async () => undefined,
                close() {},
            };
        }, undefined, turn);
        const invoke = action => tool.execute({ action, url }, {
            agent: { session: { header: {} } }, callId: action, signal: new AbortController().signal,
        });
        if (stage === 'approval') await assert.rejects(invoke('open'), /Approval unavailable/);
        else if (stage === 'launch') await assert.rejects(invoke('open'), /No Chrome/);
        else {
            await invoke('open');
            await assert.rejects(invoke('sign_in'), /still asks to sign in/);
        }
        await end();
        await assert.rejects(invoke('open'), /new user request/);
        assert.throws(() => program({ action: 'read', app: 'org.example.Mail' }, undefined, turn), /new user request/);
        assert.equal(asks, stage === 'resume' ? 5 : 1);
    }
});
