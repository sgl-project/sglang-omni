import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { test } from 'node:test';
import { launch, registerBrowser } from './browser.mjs';

function fixture(start, approve) {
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
            async (visible, selected) => {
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
                `<form><input name=to aria-label=To><input name=cc aria-label=Cc><input name=bcc aria-label=Bcc><input name=subject aria-label=Subject><textarea name=body aria-label=Body></textarea><button type=button onclick="fetch('/outbox',{method:'POST',body:JSON.stringify(Object.fromEntries(new FormData(this.form)))})">发送</button></form>`,
            );
        });
        await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
        t.after(() => server.close());
        const url = 'http://127.0.0.1:' + server.address().port + '/';
        const draft = {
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
                if (decision === 'change')
                    await browser.run(
                        { action: 'fill', url, element: '1', label: 'To', value: 'other@example.invalid' },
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
                if (fields.length === 6) break;
            } catch {}
            await new Promise((r) => setTimeout(r, 50));
        }
        assert.equal(fields.length, 6);
        const fill = async (field, value) =>
            f.run({ action: 'fill', url, element: field.id, label: field.label, value });
        for (const field of fields.slice(0, 5)) await fill(field, draft[field.label.toLowerCase()]);
        const send = async () => {
            await read();
            return f.run({ action: 'click', url, element: '6', label: '发送' });
        };
        await assert.rejects(send(), /declined/);
        decision = 'change';
        await assert.rejects(send(), /changed/);
        assert.equal(outbox.length, 0);
        await fill(fields[0], draft.to);
        decision = 'allow';
        await send();
        for (let i = 0; i < 40 && !outbox.length; i++) await new Promise((r) => setTimeout(r, 25));
        assert.equal(reviews, 3);
        assert.deepEqual(outbox, [draft]);
    },
);
