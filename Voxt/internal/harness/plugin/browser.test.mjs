import assert from 'node:assert/strict';
import test from 'node:test';
import { registerBrowser } from './browser.mjs';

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
