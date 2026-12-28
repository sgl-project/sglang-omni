import assert from 'node:assert/strict';
import childProcess, { execFileSync } from 'node:child_process';
import { existsSync, mkdtempSync, readdirSync, readFileSync, realpathSync, rmSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:https';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { launch, registerBrowser } from './browser.mjs';

// A site with an account on this Mac, in the real Chrome. The user's window is headless too, and their part is played by
// the approval: they sign in before they say so.
async function site(t) {
    const home = realpathSync(mkdtempSync(join(tmpdir(), 'voxt-signin-test-'))), original = process.env.HOME;
    process.env.HOME = home;
    execFileSync('/usr/bin/openssl', ['req', '-x509', '-newkey', 'rsa:2048', '-nodes', '-days', '1', '-subj', '/CN=app.example', '-keyout', join(home, 'key'), '-out', join(home, 'cert')], { stdio: 'ignore' });
    const state = { home, signed: false, valid: true, requests: [], windows: [], cards: [] };
    const server = createServer({ key: readFileSync(join(home, 'key')), cert: readFileSync(join(home, 'cert')) }, (req, res) => {
        const at = req.headers.host + req.url, cookies = (req.headers.cookie ?? '').split('; ').sort().join(' ');
        if (req.url === '/favicon.ico') return res.writeHead(404).end();
        if (req.url === '/signed') return res.end(String(state.signed));
        state.requests.push(at + ' ' + cookies);
        res.setHeader('Content-Type', 'text/html; charset=utf-8');
        if (req.url === '/login')
            return res.end('Sign in<input type=password><script>setInterval(async () => { if (await (await fetch("/signed")).text() === "true") location = "/enter"; }, 50)</script>');
        if (req.url === '/enter') {
            res.setHeader('Set-Cookie', ['session=one; Secure; HttpOnly; Path=/', 'lasting=two; Secure; HttpOnly; Path=/; Max-Age=86400']);
            return res.writeHead(302, { Location: '/' }).end();
        }
        if (!state.valid || !cookies) return res.writeHead(302, { Location: '/login' }).end();
        res.end(`<h1>Inbox</h1>3 unread<a href="/mail/1">First</a><button>Archive now</button><button>Do it</button>
            <button onclick="fetch('/sent')">Delete all</button>
            <div role="tab" tabindex="0">Other</div><div role="listbox"><div role="option">Ana: Plan</div></div>
            <div role="textbox" contenteditable="true" aria-label="Notes">x</div>`);
    });
    await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
    const { port } = server.address(), spawn = childProcess.spawn;
    t.mock.method(childProcess, 'spawn', (file, args, options) => {
        state.windows.push(!args.includes('--headless=new'));
        return spawn(file, [...new Set(['--headless=new', '--use-mock-keychain', '--password-store=basic', '--ignore-certificate-errors',
            '--host-resolver-rules=MAP *.example 127.0.0.1:' + port, ...args])], options);
    });
    const turn = { remembered: new Set() };
    let tool, call = 0;
    const labels = { site: 'Site', active: 'Active', paused: 'Paused', outside: 'Outside' };
    state.close = registerBrowser({
        effect() {}, tools: { register(it) { tool = it; } },
        async waterfall(_, method, { reason, callId }) {
            const facts = JSON.parse(reason.slice('voxt-facts:'.length));
            state.cards.push(facts);
            return await state.answer?.(facts, () => turn.remembered.add('root ' + callId)) === false ? 'rejected' : 'allowed-once';
        },
    }, x => x, x => x, launch, labels, turn);
    state.turn = turn;
    state.run = (action, url, more) => tool.execute({ action, url, description: 'test', ...more },
        { agent: { id: 'root', session: { header: {} } }, callId: String(++call), signal: AbortSignal.timeout(30000) });
    // What Voxt writes once the step has ended well.
    state.save = (name, id, hosts) => writeFileSync(join(state.folder, name, 'voxt-site.json'), JSON.stringify({ id, hosts }));
    state.folder = join(home, 'Library/Application Support/Voxt/TaskBrowser');
    state.names = () => readdirSync(state.folder).sort();
    t.after(async () => {
        await state.close();
        server.closeAllConnections();
        server.close();
        process.env.HOME = original;
        rmSync(home, { recursive: true, force: true, maxRetries: 3 });
    });
    return state;
}

const real = { skip: process.env.VOXT_TEST_CHROME !== '1', timeout: 90000 };
const url = 'https://app.example/';

test('one sign-in serves later tasks without a window, until the site ends it', real, async t => {
    const s = await site(t);
    s.answer = ({ stage }, remember) => {
        if (stage === 'ask') remember();
        if (stage === 'done') { s.signed = true; return new Promise(resolve => setTimeout(resolve, 500)); }
    };
    assert.match(await s.run('sign_in', url), /The user signed in\. Read https:\/\/app\.example\/ /);
    const [ask, done] = s.cards, id = done.account;
    assert.equal(ask.account, 'once:' + id);
    assert.match(id, /^[\w-]{36}$/);
    assert.match(await s.run('read', url), /3 unread/);
    s.save('app.example', id, ['app.example']);
    await s.close();
    assert.deepEqual(s.windows, [true]);

    // The next task.
    s.requests.length = s.cards.length = 0;
    const page = JSON.parse(await s.run('open', url));
    assert.match(page.text, /3 unread/);
    assert.deepEqual(s.windows, [true, false]);
    assert.deepEqual(s.requests, ['app.example/ lasting=two session=one'], 'both kinds of cookie are there, and no old tab loads');
    assert.deepEqual(s.cards.map(({ op, account }) => [op, account]), [['open', id], ['read', id]]);
    // Only a control that is recognised is seen to be harmless.
    const sure = {};
    for (const [element, , label] of page.controls) {
        await s.run(label === 'Notes' ? 'fill' : 'click', url, { element, changes: 'no', ...(label === 'Notes' ? { value: 'y' } : {}) });
        sure[label] = s.cards.at(-1).control.sure;
        await s.run('read', url);
    }
    assert.deepEqual(sure, { 'Archive now': false, 'Do it': false, Other: true, 'Ana: Plan': false, Notes: true, 'Delete all': false });

    // Without a window the user still answers before something goes out.
    const sent = s.requests.length;
    s.answer = ({ control }) => !control?.acts;
    await assert.rejects(s.run('click', url, { label: 'Delete all', changes: 'no' }), /declined/);
    assert.deepEqual([s.cards.at(-1).control.acts, s.cards.at(-1).account], [true, id]);
    assert.ok(!s.requests.slice(sent).some((request) => request.includes('/sent')), 'sent without the user');
    s.answer = undefined;

    // Another site gets another browser, without the account.
    s.requests.length = s.cards.length = 0;
    await s.run('open', 'https://news.example/').catch(() => {});
    assert.equal(s.requests[0], 'news.example/ ');
    assert.equal(s.cards[0].account, '');
    await s.close();

    // The site ended the session: the window comes back, on the same profile.
    s.valid = s.signed = false;
    assert.match(await s.run('open', url), /asks to sign in/);
    s.answer = ({ stage }) => {
        if (stage !== 'done') return;
        s.valid = s.signed = true;
        return new Promise(resolve => setTimeout(resolve, 500));
    };
    assert.match(await s.run('sign_in', url), /The user signed in/);
    assert.equal(s.windows.at(-1), true);
    assert.equal(s.cards.at(-1).account, id);
    await s.close();
    assert.deepEqual(s.names(), ['app.example', 'app.example.lock']);
});

test('a sign-in that is cancelled or fails leaves nothing, and one for now is not kept', real, async t => {
    const s = await site(t);
    for (const stage of ['ask', 'done', 'again']) {
        s.turn.stopped = false;
        s.answer = (facts, remember) => {
            if (facts.stage === 'ask') remember();
            return facts.stage !== stage;
        };
        await assert.rejects(s.run('sign_in', url), /declined/);
        assert.deepEqual(existsSync(s.folder) ? s.names() : [], [], stage);
    }
    s.turn.stopped = false;
    s.answer = ({ stage }) => {
        if (stage === 'done') { s.signed = true; return new Promise(resolve => setTimeout(resolve, 500)); }
    };
    await s.run('sign_in', url);
    assert.match(s.cards.at(-1).account, /^once:/);
    await assert.rejects(s.run('open', 'https://news.example/'), /only opens pages of https:\/\/app\.example/);
    await s.close();
    assert.deepEqual(s.names(), []);
});
