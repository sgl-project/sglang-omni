import assert from 'node:assert/strict';
import { mkdir, mkdtemp, rm, symlink } from 'node:fs/promises';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { launch, registerBrowser } from './browser.mjs';

test('a saved profile never follows a symlink', async (t) => {
    const root = await mkdtemp(join(tmpdir(), 'voxt-test-'));
    t.after(() => rm(root, { recursive: true, force: true }));
    await symlink(tmpdir(), join(root, 'chrome-gmail'));
    await assert.rejects(launch(false, { path: 'mock', privateFlag: '--incognito' }, { root, origin: 'https://mail.google.com' }), /Unsafe mailbox/);
});

test('Chrome keeps a site session across launches only in the approved mailbox profile', {
    skip: process.env.VOXT_TEST_CHROME !== '1',
}, async (t) => {
    const root = await mkdtemp(join(tmpdir(), 'voxt-test-'));
    const gmail = { root, origin: 'https://mail.google.com' };
    const github = { root, origin: 'https://github.com' };
    await mkdir(join(root, 'chrome-github.com'), { mode: 0o700 });
    const outlook = { root, origin: 'https://outlook.live.com' };
    t.after(() => rm(root, { recursive: true, force: true }));
    const visits = [];
    const server = createServer((req, res) => {
        if (req.url === '/') {
            visits.push(req.headers.cookie || '');
            if (visits.length === 1 || visits.length === 5) res.setHeader('Set-Cookie', 'fixture=ok; HttpOnly; Max-Age=300; Path=/');
        }
        res.end('test');
    });
    await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
    t.after(() => server.close());
    const url = 'http://127.0.0.1:' + server.address().port + '/';
    for (const profile of [gmail, undefined, outlook, gmail, github, undefined, github]) {
        const browser = await launch(false, undefined, profile);
        try {
            await browser.run({ action: 'open', url }, AbortSignal.timeout(10000));
            if (profile) await assert.rejects(launch(false, undefined, profile), /in use/);
        } finally {
            browser.close();
            await browser.exited;
        }
    }
    assert.deepEqual(visits, ['', '', '', 'fixture=ok', '', '', 'fixture=ok']);
});

test('four saved sites require explicit permission, keep separate profiles and refuse credential pages', async (t) => {
    const root = await mkdtemp(join(tmpdir(), 'voxt-sites-'));
    t.after(() => rm(root, { recursive: true, force: true }));
    let tool, allow = false;
    const launches = [], reasons = [];
    const finish = registerBrowser({
        effect() {},
        tools: { register(t) { tool = t; } },
        waterfall: async (_, method, req) => {
            reasons.push(req.reason);
            return allow ? 'allowed-once' : 'rejected';
        },
    }, x => x, x => x, async (visible, selected, profile) => {
        assert.equal(visible, false);
        launches.push(profile);
        return { close() {}, run: async () => 'ok' };
    }, async () => ({ path: 'mock', privateFlag: '--incognito' }), undefined, undefined, root);
    const open = url => tool.execute({ action: 'open', url }, {
        agent: { session: { header: {} } }, callId: '1', signal: new AbortController().signal,
    });
    for (const host of ['github.com', 'x.com', 'www.youtube.com', 'www.linkedin.com']) {
        const origin = 'https://' + host;
        const account = host === 'www.youtube.com' ? origin + '/feed/subscriptions' : origin;
        await mkdir(join(root, 'chrome-' + host), { mode: 0o700 });
        allow = false;
        await assert.rejects(open(account), /declined/);
        assert.equal(launches.length, 0);
        assert.equal(reasons.pop(), 'voxt-browser-site');
        allow = true;
        await assert.rejects(open(origin + '/login'), /manual/);
        await open(account);
        assert.deepEqual(launches.pop(), { root, origin });
        assert.equal(reasons.pop(), 'voxt-browser-site');
        await open(origin + '.evil.invalid/');
        assert.equal(reasons.pop(), 'voxt-browser-action');
        assert.deepEqual(launches.splice(0), [undefined]);
        finish();
    }
});

test('public YouTube links use a temporary browser even with a locked site and mailbox', async (t) => {
    const root = await mkdtemp(join(tmpdir(), 'voxt-youtube-'));
    t.after(() => rm(root, { recursive: true, force: true }));
    const selected = { path: 'mock', privateFlag: '--incognito' };
    for (const name of ['www.youtube.com', 'gmail']) {
        const dir = join(root, 'chrome-' + name);
        await mkdir(dir, { mode: 0o700 });
        await symlink('test-' + process.pid, join(dir, 'SingletonLock'));
    }
    const youtube = 'https://www.youtube.com';
    await assert.rejects(launch(false, selected, { root, origin: youtube }), /www\.youtube\.com is in use/);
    await assert.rejects(launch(false, selected, { root, origin: 'https://mail.google.com' }), /Mailbox is in use/);
    let tool;
    const reasons = [], launches = [];
    const finish = registerBrowser({
        effect() {},
        tools: { register(t) { tool = t; } },
        waterfall: async (_, method, req) => {
            reasons.push(req.reason);
            return 'allowed-once';
        },
    }, x => x, x => x, async (_, target, profile) => {
        launches.push(profile?.origin);
        return { close() {}, run: async (args) => args.url };
    }, async () => selected, undefined, root, root);
    t.after(finish);
    const open = url => tool.execute({ action: 'open', url }, {
        agent: { session: { header: {} } }, callId: '1', signal: new AbortController().signal,
    });
    await open(youtube + '/feed/subscriptions');
    assert.equal(reasons.pop(), 'voxt-browser-site');
    for (const path of ['/', '/watch?v=jNQXAC9IVRw', '/shorts/jNQXAC9IVRw', '/results?search_query=music', '/@artist']) {
        assert.equal(await open(youtube + path), youtube + path);
        assert.equal(reasons.pop(), 'voxt-browser-action');
    }
    assert.deepEqual(launches, [youtube, undefined]);
    await assert.rejects(open(youtube + '/account'), /manual/);
});
