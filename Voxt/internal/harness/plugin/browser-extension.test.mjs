import assert from 'node:assert/strict';
import { createServer } from 'node:net';
import { once } from 'node:events';
import { chmod, mkdir, mkdtemp, realpath, rm } from 'node:fs/promises';
import { join } from 'node:path';
import test from 'node:test';
import { extensionBrowser } from './browser-extension.mjs';
import { registerBrowser } from './browser.mjs';

const url = 'https://example.org/';
async function host(t, reply) {
    const prior = process.env.HOME;
    const root = await realpath(await mkdtemp('/tmp/v26-'));
    process.env.HOME = root;
    const dir = join(root, 'Library/Application Support/Voxt/ChromeBridge');
    await mkdir(dir, { recursive: true, mode: 0o700 });
    const server = createServer(socket => {
        socket.on('error', () => {});
        socket.on('data', data => {
            const request = JSON.parse(data);
            const response = reply(request);
            if (response) socket.write(JSON.stringify(response) + '\n');
        });
    });
    t.after(async () => {
        if (prior === undefined) delete process.env.HOME;
        else process.env.HOME = prior;
        server.close();
        await rm(root, { recursive: true, force: true });
    });
    const path = join(dir, 'bridge.sock');
    server.listen(path);
    await once(server, 'listening');
    await chmod(path, 0o600);
    return path;
}
const options = { skip: process.platform === 'win32' };
test('Chrome extension reads one authorized document, rejects mutations and cancels a pending read', options, async t => {
    const actions = [];
    const path = await host(t, ({ session, id, action }) => {
        actions.push(action);
        if (actions.length === 3) return;
        return { id, session, ok: true, result: action === 'open' ? 'Opened' :
            JSON.stringify({ text: 'Inbox (3)', controls: [], truncated: false, notForModel: true }) };
    });
    const controller = new AbortController();
    const read = { action: 'read', url };
    const browser = await extensionBrowser();
    t.after(browser.close);
    const run = args => browser.run(args, controller.signal);
    await assert.rejects(run(read));
    assert.match(await run({ action: 'open', url }), /Navigation/);
    await assert.rejects(run({ action: 'fill', url }));
    await assert.rejects(run({ action: 'read', url: url + 'other' }));
    assert.deepEqual(JSON.parse(await run(read)), { text: 'Inbox (3)', controls: [], truncated: false });
    assert.deepEqual(actions, ['open', 'read']);
    const pending = run(read);
    controller.abort();
    await assert.rejects(pending);
    await chmod(path, 0o666);
    await assert.rejects(extensionBrowser(), /Connect/);
});
test('Chrome extension refuses mismatched replies and never falls back to a different profile', options, async t => {
    await host(t, ({ id }) => ({ id, session: 'stale', ok: true, result: 'bad' }));
    let tool, approved = 0;
    const ctx = {
        effect() {}, tools: { register(value) { tool = value; } },
        async waterfall(_, method, ask) {
            assert.equal(ask.reason, 'voxt-extension-action');
            approved++;
            return 'allowed-once';
        },
    };
    const close = registerBrowser(ctx, x => x, x => x, () => assert.fail('fallback'), { extension: 'true' });
    t.after(close);
    const invoke = action => tool.execute({ action, url }, { callId: 'id', agent: { session: { header: {} } }, signal: AbortSignal.timeout(3500) });
    assert.deepEqual(tool.parameters.action.enum, ['open','read']);
    await assert.rejects(invoke('click'), /read-only/);
    await assert.rejects(invoke('open'), /blocked/);
    assert.equal(approved, 1);
});
