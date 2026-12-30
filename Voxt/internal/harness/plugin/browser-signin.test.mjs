import assert from 'node:assert/strict';
import childProcess, { execFileSync } from 'node:child_process';
import { existsSync, mkdtempSync, readdirSync, readFileSync, realpathSync, rmSync } from 'node:fs';
import { createServer } from 'node:https';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { launch, registerBrowser } from './browser.mjs';

// A site with an account on this Mac, in the real Chrome. The user's window is headless too, and their part is played by
// the approval: they sign in before they say so.
async function site(t) {
    const home = realpathSync(mkdtempSync(join(tmpdir(), 'voxt-signin-test-'))), original = process.env.HOME;
    const userProfile = process.env.USERPROFILE;
    process.env.HOME = home;
    process.env.USERPROFILE = home; // os.homedir on Windows
    execFileSync(process.platform === 'win32' ? 'openssl' : '/usr/bin/openssl', ['req', '-x509', '-newkey', 'rsa:2048', '-nodes', '-days', '1', '-subj', '/CN=app.example', '-keyout', join(home, 'key'), '-out', join(home, 'cert')], { stdio: 'ignore' });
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
    const turn = {};
    let tool, call = 0;
    const labels = { site: 'Site', active: 'Active', paused: 'Paused', outside: 'Outside' };
    state.close = registerBrowser({
        effect() {}, tools: { register(it) { tool = it; } },
        async waterfall(_, method, { reason }) {
            const facts = JSON.parse(reason.slice('voxt-facts:'.length));
            state.cards.push(facts);
            return await state.answer?.(facts) === false ? 'rejected' : 'allowed-once';
        },
    }, x => x, x => x, launch, labels, turn);
    state.turn = turn;
    state.run = (action, url, more) => tool.execute({ action, url, description: 'test', ...more },
        { agent: { id: 'root', session: { header: {} } }, callId: String(++call), signal: AbortSignal.timeout(30000) });
    state.folder = process.platform === 'win32' ? join(home, 'AppData', 'Local', 'Voxt', 'TaskBrowser') : join(home, 'Library/Application Support/Voxt/TaskBrowser');
    state.names = () => readdirSync(state.folder).sort();
    t.after(async () => {
        await state.close();
        server.closeAllConnections();
        server.close();
        process.env.HOME = original;
        if (userProfile === undefined) delete process.env.USERPROFILE;
        else process.env.USERPROFILE = userProfile;
        rmSync(home, { recursive: true, force: true, maxRetries: 3 });
    });
    return state;
}

const real = { skip: process.env.VOXT_TEST_CHROME !== '1', timeout: 90000 };
const url = 'https://app.example/';

test('the page of a sign-in is read without its window, and what it does still asks', real, async t => {
    const s = await site(t);
    s.answer = ({ stage }) => {
        if (stage === 'done') { s.signed = true; return new Promise(resolve => setTimeout(resolve, 500)); }
    };
    assert.match(await s.run('sign_in', url), /The user signed in\. Read https:\/\/app\.example\/ /);
    const { account } = s.cards[0], page = JSON.parse(await s.run('read', url));
    assert.match(page.text, /3 unread/);
    // Only a control that is recognised is seen to be harmless.
    const sure = {};
    for (const [element, , label] of page.controls) {
        await s.run(label === 'Notes' ? 'fill' : 'click', url, { element, changes: 'no', ...(label === 'Notes' ? { value: 'y' } : {}) });
        sure[label] = s.cards.at(-1).control.sure;
        await s.run('read', url);
    }
    assert.deepEqual(sure, { 'Archive now': false, 'Do it': false, Other: true, 'Ana: Plan': false, Notes: false, 'Delete all': false });
    const sent = s.requests.length;
    s.answer = ({ control }) => !control?.acts;
    await assert.rejects(s.run('click', url, { label: 'Delete all', changes: 'no' }), /declined/);
    assert.deepEqual([s.cards.at(-1).control.acts, s.cards.at(-1).account], [true, account]);
    assert.ok(!s.requests.slice(sent).some((request) => request.includes('/sent')), 'sent without the user');
});

test('a sign-in leaves nothing on this Mac, also if it is cancelled or fails', real, async t => {
    const s = await site(t);
    for (const stage of ['ask', 'done', 'again']) {
        s.turn.stopped = false;
        s.answer = facts => facts.stage !== stage;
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
