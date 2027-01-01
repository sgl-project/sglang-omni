import assert from 'node:assert/strict';
import { mkdtempSync, realpathSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import childProcess from 'node:child_process';
import { createServer } from 'node:http';
import { test } from 'node:test';
import { launch, registerBrowser } from './browser.mjs';

// Not the user's own task browser.
process.env.HOME = realpathSync(mkdtempSync(join(tmpdir(), 'voxt-browser-test-')));
process.on('exit', () => rmSync(process.env.HOME, { recursive: true, force: true }));

// Real-browser fixtures use only disposable profiles and never need macOS credentials.
function isolateKeychain(t) {
    const spawn = childProcess.spawn;
    t.mock.method(childProcess, 'spawn', (file, args, options) => {
        assert.ok(args.includes('--incognito'));
        return spawn(file, ['--use-mock-keychain', ...args], options);
    });
}

function fixture(start, approve, turn = {}) {
    let tool,
        call = 0;
    const close = registerBrowser(
        {
            effect() {},
            tools: {
                register(t) {
                    tool = t;
                },
            },
            waterfall: async (_, method, req) => {
                assert.equal(method, 'approval/request');
                return (await approve(JSON.parse(req.reason.slice('voxt-facts:'.length)))) ? 'allowed-once' : 'rejected';
            },
        },
        (x) => x,
        (x) => x,
        start,
        undefined,
        turn,
    );
    return {
        close,
        run: (args) =>
            tool.execute(
                { ...args, description: 'test' },
                {
                    agent: { session: { header: {} } },
                    callId: String(++call),
                    signal: new AbortController().signal,
                },
            ),
    };
}

test('login requires an explicit window and a separate return decision', async () => {
    for (const deny of ['ask', 'done', 'not-ready', 'none']) {
        const log = [];
        const url = 'https://mail.google.com/';
        const f = fixture(
            async (visible) => {
                log.push(visible ? 'visible' : 'hidden');
                return {
                    run: async () => 'Opened',
                    close: () => log.push('closed'),
                    resume: async () => deny === 'not-ready' ? undefined : 'The user signed in.',
                };
            },
            ({ op, stage }) => {
                log.push(op);
                return stage !== deny;
            },
        );
        await f.run({ action: 'open', url });
        const reading = f.run({ action: 'sign_in', url });
        if (deny === 'none') assert.match(await reading, /signed in/);
        else {
            await assert.rejects(reading, deny === 'not-ready' ? /still asks to sign in/ : /declined/);
            assert.equal(log.filter(r => r === 'sign_in').length, { ask: 1, done: 2, 'not-ready': 4 }[deny]);
            const before = log.length;
            // A sign-in that failed ends the turn's browsing. One the user declined does not.
            if (deny === 'not-ready') {
                await assert.rejects(f.run({ action: 'open', url }), /Wait for a new user request/);
                assert.equal(log.length, before);
            } else assert.equal(await f.run({ action: 'open', url }), 'Opened');
        }
        f.close();
        assert.equal(log.includes('visible'), deny !== 'ask');
        assert.equal(log.filter((x) => x === 'closed').length, { ask: 1, done: 3 }[deny] ?? 2);
    }
});

test(
    'isolated Chrome sends only the reviewed message to a local test outbox',
    { skip: process.env.VOXT_TEST_CHROME !== '1' },
    async (t) => {
        isolateKeychain(t);
        const outbox = [];
        const server = createServer((req, res) => {
            if (req.url === '/outbox') {
                let data = '';
                req.on('data', (b) => (data += b));
                req.on('end', () => {
                    outbox.push(JSON.parse(data));
                    res.end('ok');
                });
                return;
            }
            res.setHeader('Content-Type', 'text/html; charset=utf-8');
            res.end(
                `<form>
                    <input name=to aria-label=To><input name=cc aria-label=Cc><input name=bcc aria-label=Bcc>
                    <input name=subject aria-label=Subject><textarea name=body aria-label=Body></textarea>
                    <button type=button onclick="fetch('/outbox',{method:'POST',body:JSON.stringify(Object.fromEntries(new FormData(this.form)))})">发送</button>
                    <input name=from aria-label=From>
                </form>
                <script>
                    const from = document.querySelector('[name=from]');
                    from.form.querySelector('button').addEventListener('click', () => {
                        from.form.bcc.outerHTML = '<select name=bcc multiple>' +
                            '<option selected>qa@example.invalid</option><option selected>other@example.invalid</option></select>';
                    });
                    from.oninput = () => {
                        from.form.querySelector('input[type=hidden]')?.remove();
                        if (from.value === 'duplicate@example.invalid')
                            from.insertAdjacentHTML('afterend', '<input type=hidden name=from value=other@example.invalid>');
                    };
                </script>`,
            );
        });
        await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
        t.after(() => server.close());
        const url = 'http://127.0.0.1:' + server.address().port + '/';
        const draft = {
            from: 'sender@example.invalid',
            to: 'team@example.invalid',
            cc: 'design@example.invalid',
            bcc: 'qa@example.invalid',
            subject: '周五演示',
            body: '大家好，\n\n下午三点见。',
        };
        const turn = {};
        let senderReviews = 0;
        let browser,
            decision = 'deny',
            reviews = 0;
        const f = fixture(
            async () => (browser = await launch()),
            async ({ op, mail: review }) => {
                if (op !== 'mail_send') return true;
                assert.deepEqual(review, draft);
                if (decision === 'sender') senderReviews++;
                else reviews++;
                if (decision === 'change' || decision === 'sender')
                    await browser.run(
                        {
                            action: 'fill', url, element: decision === 'sender' ? '7' : '1',
                            label: decision === 'sender' ? 'From' : 'To', value: 'other@example.invalid',
                        },
                        new AbortController().signal,
                    );
                return decision !== 'deny';
            },
            turn,
        );
        t.after(f.close);
        // An open can return the page. A read of the same page then says that it is unchanged.
        let page = await f.run({ action: 'open', url });
        const read = async () => {
            const next = await f.run({ action: 'read', url });
            if (!next.startsWith('Page unchanged')) page = next;
            return JSON.parse(page).controls.map(([id, type, label]) => ({ id, type, label }));
        };
        let fields;
        for (let i = 0; i < 25; i++) {
            try {
                fields = await read();
                if (fields.length === 7) break;
            } catch {}
            await new Promise((r) => setTimeout(r, 50));
        }
        assert.equal(fields.length, 7);
        const fill = async (field, value) =>
            f.run({ action: 'fill', url, element: field.id, label: field.label, value });
        for (const field of fields.slice(0, 5)) await fill(field, draft[field.label.toLowerCase()]);
        await fill(fields[6], draft.from);
        const send = async () => {
            const button = (await read()).find(c => c.label === '发送');
            return f.run({ action: 'click', url, element: button.id, label: button.label });
        };
        await assert.rejects(send(), /declined/);
        decision = 'change';
        await assert.rejects(send(), /changed/);
        assert.equal(outbox.length, 0);
        await fill(fields[0], draft.to);
        for (const invalid of ['not-an-address', 'A@example.invalid, B@example.invalid', 'duplicate@example.invalid']) {
            await fill(fields[6], invalid);
            await assert.rejects(send(), /verify the sender/);
        }
        await fill(fields[6], draft.from);
        decision = 'sender';
        await assert.rejects(send(), /changed/);
        assert.equal(senderReviews, 1);
        assert.equal(outbox.length, 0);
        await fill(fields[6], draft.from);
        decision = 'allow';
        assert.match(await send(), /Delivery unconfirmed/);
        await assert.rejects(send(), /Do not send again/);
        turn.sendAttempted = false; // A fresh request may ask again.
        for (let i = 0; i < 40 && !outbox.length; i++) await new Promise((r) => setTimeout(r, 25));
        // The next draft includes a second Bcc that select.value does not show.
        await assert.rejects(send(), /verify the sender/);
        assert.equal(reviews, 3);
        assert.deepEqual(outbox, [draft]);
    },
);

test('an uncertain send blocks another click until the turn ends, even after reopening', async (t) => {
    const url = 'https://mail.google.com/';
    const send = { action: 'click', url, element: '1', label: 'Send' };
    for (const disconnect of [false, true]) {
        const turn = {};
        let clicks = 0, approvals = 0;
        const f = fixture(async () => ({
            preview: async () => JSON.stringify({ from: 'sender@example.invalid', to: 'user@example.invalid', body: 'test' }),
            run: async ({ action }) => {
                if (action !== 'click') return action;
                clicks++;
                if (disconnect) throw Error('Task browser closed');
                return 'Clicked';
            },
            close() {},
        }), ({ op }) => {
            if (op === 'mail_send') approvals++;
            return true;
        }, turn);
        t.after(f.close);
        await f.run({ action: 'open', url });
        if (disconnect) await assert.rejects(f.run(send), /Sent/);
        else assert.match(await f.run(send), /Sent/);
        await f.run({ action: 'open', url });
        assert.equal(await f.run({ action: 'read', url }), 'read');
        await assert.rejects(f.run({ ...send, label: '发送', element: '2' }), /Sent/);
        assert.equal(clicks, 1);
        assert.equal(approvals, 1);
        await f.close();
        await f.run({ action: 'open', url });
        await assert.rejects(f.run({ ...send, label: 'Envoyer' }), /Sent/);
        turn.sendAttempted = false; // Host starts a new user turn.
        if (disconnect) await assert.rejects(f.run(send), /Sent/);
        else assert.match(await f.run(send), /Sent/);
        assert.equal(clicks, 2);
        assert.equal(approvals, 2);
    }
});

test('visible task tab pauses on takeover and never moves to a different site', {
    skip: process.env.VOXT_TEST_CHROME_VISIBLE !== '1', timeout: 45000,
}, async (t) => {
    isolateKeychain(t);
    const ready = Promise.withResolvers(), paused = Promise.withResolvers();
    const server = createServer((req, res) => {
        if (req.url.startsWith('/ready?')) {
            ready.resolve(decodeURIComponent(req.url.split('?')[1]));
            res.end();
        } else if (req.url.startsWith('/paused?')) {
            paused.resolve(decodeURIComponent(req.url.split('?')[1]));
            res.end();
        } else if (req.url === '/mail/') {
            res.setHeader('Content-Type', 'text/html; charset=utf-8');
            res.end(`<title>Inbox</title><main role="main">Messages<div role="grid"></div></main>
                <input aria-label="Subject"><script>
                document.title = 'Inbox (2)';
                document.addEventListener('visibilitychange', () => document.hidden && requestAnimationFrame(() => document.querySelector('[role=grid]').append('Drawn row')));
                addEventListener('load', () => fetch('/ready?' + encodeURIComponent(document.title)));
                document.querySelector('input').addEventListener('input', () => {
                    const before = document.title;
                    window.dispatchEvent(new Event('focus'));
                    fetch('/paused?' + encodeURIComponent(before + '|' + document.title));
                }, { once: true });
                </script>`);
        } else res.end();
    });
    await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
    t.after(() => { server.closeAllConnections(); server.close(); });
    const origin = 'http://127.0.0.1:' + server.address().port, url = origin + '/mail/';
    const browser = await launch(true, { site: 'Site', paused: 'Paused', active: 'Active', outside: 'Outside' }, { id: 'once:test', hosts: [] });
    t.after(browser.close);
    const run = (action, target = url) => browser.run({
        action, url: target, element: '1', label: 'Subject', value: 'test',
    }, new AbortController().signal);
    await run('open');
    assert.equal(await ready.promise, '[Voxt AI · Paused] Inbox (2)');
    await assert.rejects(run('read'), /approved session/);
    assert.match(await browser.resume(new URL(url)), /signed in/);
    await assert.rejects(run('read', url.replace('127.0.0.1', 'localhost')), /approved session/);
    const snapshot = JSON.parse(await run('read'));
    assert.equal(snapshot.controls[0][2], 'Subject');
    assert.doesNotMatch(snapshot.text, /Voxt/);
    assert.match(snapshot.text, /Drawn row/, 'a minimized page still draws its lists');
    assert.match(await run('fill'), /Filled/);
    assert.equal(await paused.promise, '[Voxt AI · Active] Inbox (2)|[Voxt AI · Paused] Inbox (2)');
    await assert.rejects(run('fill'), /changed/);
    await run('read');
    assert.match(await run('fill'), /Filled/);
    browser.close();
    await assert.rejects(run('read'), /closed/);
});

test('a second local browser keeps its storage and controls after task cancellation and close', {
    skip: process.env.VOXT_TEST_CHROME !== '1', timeout: 60000,
}, async (t) => {
    isolateKeychain(t);
    const server = createServer((req, res) => {
        res.setHeader('Content-Type', 'text/html');
        res.end(`<body><script>
            document.body.textContent = localStorage.owner || 'fresh profile';
            localStorage.owner = 'previous visit';
        </script><input aria-label="Search">`);
    });
    await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
    t.after(() => server.close());
    const url = 'http://127.0.0.1:' + server.address().port + '/';
    const other = await launch();
    t.after(other.close);
    const visit = async (browser, path) => {
        const signal = AbortSignal.timeout(15000);
        await browser.run({ action: 'open', url: url + path }, signal);
        for (;;) {
            signal.throwIfAborted();
            try {
                const snapshot = JSON.parse(await browser.run({ action: 'read', url: url + path }, signal));
                if (snapshot.controls.length) return snapshot.text;
            } catch (error) {
                if (!/changed|command failed/.test(error.message)) throw error;
            }
            await new Promise(resolve => setTimeout(resolve, 50));
        }
    };
    assert.equal(await visit(other, 'first'), 'fresh profile');
    const task = await launch();
    t.after(task.close);
    assert.equal(await visit(task, 'first'), 'fresh profile');
    const controller = new AbortController();
    const pending = task.run({ action: 'read', url: url + 'first' }, controller.signal);
    controller.abort();
    await assert.rejects(pending, /closed/);
    await task.close();
    assert.match(await other.run({
        action: 'fill', url: url + 'first', element: '1', label: 'Search', value: 'still here',
    }, AbortSignal.timeout(5000)), /Filled/);
    assert.equal(await visit(other, 'again'), 'previous visit');
});

test('an approved task reads and changes only the signed-in loopback account', {
    skip: process.env.VOXT_TEST_CHROME !== '1', timeout: 30000,
}, async t => {
    isolateKeychain(t);
    let changes = 0;
    const server = createServer((req, res) => {
        res.setHeader('Content-Type', 'text/html');
        if (req.url === '/fixture-login') {
            res.setHeader('Set-Cookie', 'session=fixture; HttpOnly; SameSite=Strict; Path=/');
            return res.end('Fixture ready');
        }
        if (req.headers.cookie !== 'session=fixture') {
            res.writeHead(401);
            return res.end('Signed out');
        }
        if (req.url === '/archive' && req.method === 'POST') {
            changes++;
            return res.end('Inbox empty');
        }
        res.end(`Fixture account: 1 unread<button onclick="fetch('/archive',{method:'POST'})
            .then(r=>r.text()).then(text=>document.body.innerText=text)">Archive</button>`);
    });
    await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
    t.after(() => server.close());
    const url = 'http://127.0.0.1:' + server.address().port + '/';
    const browser = await launch();
    t.after(browser.close);
    const signal = AbortSignal.timeout(20000);
    const waitFor = async (url, expected) => {
        for (;;) {
            signal.throwIfAborted();
            try {
                const page = JSON.parse(await browser.run({ action: 'read', url }, signal));
                if (page.text.includes(expected)) return;
            } catch (error) {
                if (!/changed|command failed/.test(error.message)) throw error;
            }
            await new Promise(resolve => setTimeout(resolve, 50));
        }
    };
    // The fixture signs in outside the agent. No credentials enter tool arguments.
    const login = url + 'fixture-login';
    await browser.run({ action: 'open', url: login }, signal);
    await waitFor(login, 'Fixture ready');
    const approvals = [];
    const task = fixture(async () => browser, async ({ op }) => {
        approvals.push(op);
        return true;
    });
    t.after(task.close);
    const page = JSON.parse(await task.run({ action: 'open', url }));
    assert.match(page.text, /Fixture account: 1 unread/);
    const [[id, , label]] = page.controls;
    assert.equal(label, 'Archive');
    await task.run({ action: 'click', url, element: id, label });
    await waitFor(url, 'Inbox empty');
    assert.equal(JSON.parse(await task.run({ action: 'read', url })).text, 'Inbox empty');
    assert.equal(changes, 1);
    assert.deepEqual(approvals, ['open', 'read', 'click', 'read']);
});
