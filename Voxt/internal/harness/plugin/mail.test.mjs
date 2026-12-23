import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { test } from 'node:test';
import { launch, registerBrowser } from './browser.mjs';

function fixture(start, approve, mailRoot) {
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
                return (await approve(req.reason)) ? 'allowed-once' : 'rejected';
            },
        },
        (x) => x,
        (x) => x,
        start,
        async () => ({ path: 'mock-edge', privateFlag: '--inprivate' }),
        undefined,
        mailRoot,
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

test('login requires an explicit window and resumes without a second decision', async () => {
    for (const deny of ['voxt-mail-login', 'none']) {
        const log = [];
        const url = 'https://mail.google.com/';
        const f = fixture(
            async (visible, selected, profile) => {
                assert.equal(profile, undefined);
                assert.deepEqual(selected, { path: 'mock-edge', privateFlag: '--inprivate' });
                log.push(visible ? 'visible' : 'hidden');
                return {
                    run: async (args) => (args.action === 'read' ? { login: url } : 'Opened'),
                    close: () => log.push('closed'),
                    resume: async (origin) => origin + '/mail/u/0/#inbox',
                    minimize: async () => log.push('minimized'),
                };
            },
            (reason) => {
                log.push(reason);
                return reason !== deny;
            },
        );
        await f.run({ action: 'open', url });
        const reading = f.run({ action: 'read', url });
        if (deny === 'none') assert.match(await reading, /No message has been sent/);
        else await assert.rejects(reading, /declined/);
        f.close();
        assert.equal(log.includes('voxt-mail-resume'), false);
        assert.equal(log.includes('minimized'), deny === 'none');
        assert.equal(log.includes('visible'), deny !== 'voxt-mail-login');
        assert.equal(log.filter((x) => x === 'closed').length, deny === 'voxt-mail-login' ? 1 : 2);
    }
});

test(
    'isolated Chrome sends only the reviewed message to a local test outbox',
    { skip: process.env.VOXT_TEST_CHROME !== '1' },
    async (t) => {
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
                    <input name=from aria-label=From>
                    <input name=to aria-label=To><input name=cc aria-label=Cc><input name=bcc aria-label=Bcc>
                    <input name=subject aria-label=Subject><textarea name=body aria-label=Body></textarea>
                    <button type=button onclick="fetch('/outbox',{method:'POST',body:JSON.stringify(Object.fromEntries(new FormData(this.form)))})">发送</button>
                </form>
                <script>
                    const from = document.querySelector('[name=from]');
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
        let browser,
            decision = 'deny',
            reviews = 0;
        const f = fixture(
            async () => (browser = await launch()),
            async (reason) => {
                if (reason === 'voxt-browser-action') return true;
                assert.ok(reason.startsWith('voxt-mail-send:'));
                const review = JSON.parse(reason.split('voxt-mail-send:')[1]);
                assert.deepEqual(review, draft);
                reviews++;
                if (decision === 'change' || decision === 'sender')
                    await browser.run(
                        {
                            action: 'fill', url, element: decision === 'sender' ? '1' : '2',
                            label: decision === 'sender' ? 'From' : 'To', value: 'other@example.invalid',
                        },
                        new AbortController().signal,
                    );
                return decision !== 'deny';
            },
        );
        t.after(f.close);
        const read = async () => JSON.parse(await f.run({ action: 'read', url })).controls;
        await f.run({ action: 'open', url });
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
        for (const field of fields.slice(1, 6)) await fill(field, draft[field.label.toLowerCase()]);
        const send = async () => {
            await read();
            return f.run({ action: 'click', url, element: '7', label: '发送' });
        };
        await assert.rejects(send(), /verify the sender/);
        await fill(fields[0], 'A@example.invalid, B@example.invalid');
        await assert.rejects(send(), /verify the sender/);
        await fill(fields[0], 'duplicate@example.invalid');
        await assert.rejects(send(), /verify the sender/);
        assert.equal(reviews, 0);
        await fill(fields[0], draft.from);
        await assert.rejects(send(), /declined/);
        decision = 'change';
        await assert.rejects(send(), /changed/);
        assert.equal(outbox.length, 0);
        await fill(fields[1], draft.to);
        decision = 'sender';
        await assert.rejects(send(), /changed/);
        assert.equal(outbox.length, 0);
        await fill(fields[0], draft.from);
        decision = 'allow';
        assert.match(await send(), /Delivery unconfirmed/);
        await assert.rejects(send(), /Do not send again/);
        for (let i = 0; i < 40 && !outbox.length; i++) await new Promise((r) => setTimeout(r, 25));
        assert.equal(reviews, 4);
        assert.deepEqual(outbox, [draft]);
    },
);

test('only a confirmed mailbox handoff can use a saved profile', async () => {
    const origin = 'https://mail.google.com';
    for (const allow of [false, true]) {
        const profiles = [];
        const f = fixture(async (visible, selected, profile) => {
            profiles.push(profile);
            return {
                run: async (args) => args.action === 'read' ? { login: origin + '/' } : 'Opened',
                close() {},
                resume: async () => origin + '/mail/u/0/#inbox',
                minimize: async () => {},
            };
        }, (reason) => reason !== 'voxt-mail-login' || allow, '/fixture');
        await f.run({ action: 'open', url: origin + '/' });
        const reading = f.run({ action: 'read', url: origin + '/' });
        if (allow) {
            await reading;
            await assert.rejects(f.run({ action: 'read', url: 'https://example.org/' }), /separate temporary/);
            await f.run({ action: 'open', url: 'https://example.org/' });
            assert.deepEqual(profiles, [undefined, { root: '/fixture', origin }, undefined]);
        } else {
            await assert.rejects(reading, /declined/);
            assert.deepEqual(profiles, [undefined]);
        }
        f.close();
    }
});

test('an uncertain send blocks another click until the turn ends, even after reopening', async (t) => {
    const url = 'https://example.invalid/';
    const send = { action: 'click', url, element: '1', label: 'Send' };
    for (const disconnect of [false, true]) {
        let clicks = 0, approvals = 0;
        const f = fixture(async () => ({
            preview: async () => JSON.stringify({ to: 'user@example.invalid', body: 'test' }),
            run: async ({ action }) => {
                if (action !== 'click') return action;
                clicks++;
                if (disconnect) throw Error('Task browser closed');
                return 'Clicked';
            },
            close() {},
        }), (reason) => {
            if (reason.startsWith('voxt-mail-send:')) approvals++;
            return true;
        });
        t.after(f.close);
        await f.run({ action: 'open', url });
        if (disconnect) await assert.rejects(f.run(send), /Sent/);
        else assert.match(await f.run(send), /Sent/);
        await f.run({ action: 'open', url });
        assert.equal(await f.run({ action: 'read', url }), 'read');
        await assert.rejects(f.run({ ...send, label: '发送', element: '2' }), /Sent/);
        assert.equal(clicks, 1);
        assert.equal(approvals, 1);
        f.close();
        await f.run({ action: 'open', url });
        if (disconnect) await assert.rejects(f.run(send), /Sent/);
        else assert.match(await f.run(send), /Sent/);
        assert.equal(clicks, 2);
        assert.equal(approvals, 2);
    }
});
