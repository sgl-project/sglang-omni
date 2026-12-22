import assert from 'node:assert/strict';
import test from 'node:test';
import { probeMailbox, waitForMailbox } from './browser.mjs';

const gmail = 'https://mail.google.com';
const inbox = gmail + '/mail/u/0/#inbox';
const outlook = 'https://outlook.live.com';

test('never inspect sign-in, redirect, wrong-provider or non-inbox pages', async () => {
    for (const url of [
        'https://accounts.google.com/signin',
        'https://login.microsoftonline.com/',
        'https://mail.google.com.evil.invalid/mail/u/0/#inbox',
        'https://user@mail.google.com/mail/u/0/#inbox',
        'http://mail.google.com/mail/u/0/#inbox',
        outlook + '/mail/inbox',
        gmail + '/mail/u/0/?code=private',
        gmail + '/mail/u/0/#private',
        gmail + '/mail/u/0/challenge',
        gmail + '/mail/u/0/#inbox/private',
        'about:blank',
    ]) {
        const request = async (method) => {
            assert.equal(method, 'Page.getFrameTree');
            return { frameTree: { frame: { url } } };
        };
        assert.equal(await probeMailbox(request, gmail), false);
    }
});

test('check mailbox landmarks without extracting text or credentials', async () => {
    for (const href of [inbox, outlook + '/mail/0/inbox', 'https://outlook.office.com/mail/']) {
        let blocked = false,
            moved = false,
            main = true;
        const location = new URL(href);
        const request = async (method, params) => {
            if (method === 'Page.getFrameTree')
                return { frameTree: { frame: { id: 'top', url: href.split('#')[0], urlFragment: location.hash } } };
            if (method === 'Page.createIsolatedWorld') return { executionContextId: 42 };
            assert.equal(method, 'Runtime.callFunctionOn');
            assert.equal(params.executionContextId, 42);
            const document = {
                readyState: 'complete',
                get body() {
                    throw Error('must not read page text');
                },
                querySelector(selector) {
                    assert.match(selector, /password/);
                    assert.match(selector, /one-time-code/);
                    assert.match(selector, /captcha/);
                    return blocked;
                },
                querySelectorAll(selector) {
                    if (selector.includes('main') && !main) return [];
                    return [
                        {
                            getClientRects: () => [1],
                            get value() {
                                throw Error('secret');
                            },
                        },
                    ];
                },
            };
            const probe = new Function(
                'document',
                'location',
                'getComputedStyle',
                'return ' + params.functionDeclaration,
            );
            const ready = probe(document, moved ? new URL(gmail + '/challenge') : location, () => ({
                visibility: 'visible',
            }));
            return { result: { value: ready(...params.arguments.map((arg) => arg.value)) } };
        };
        assert.equal(await probeMailbox(request, location.origin), href);
        blocked = true;
        assert.equal(await probeMailbox(request, location.origin), false);
        blocked = false;
        moved = true;
        assert.equal(await probeMailbox(request, location.origin), false);
        moved = false;
        main = false;
        assert.equal(await probeMailbox(request, location.origin), false);
    }
});

test('require stable return and never report success after cancellation or timeout', async () => {
    const controller = new AbortController();
    const pages = [false, inbox, new Error(), inbox, inbox];
    let minimized = 0;
    const browser = {
        resume: async () => {
            const page = pages.shift();
            if (page instanceof Error) throw Object.assign(page, { code: 'PAGE_CHANGED' });
            return page;
        },
        minimize: async () => minimized++,
    };
    const pause = async () => {};
    assert.equal(await waitForMailbox(browser, gmail, controller.signal, pause), inbox);
    assert.equal(pages.length, 0);
    assert.equal(minimized, 1);
    await assert.rejects(waitForMailbox(browser, gmail, controller.signal, pause), /not confirmed/);
    await assert.rejects(
        waitForMailbox(browser, gmail, controller.signal, () => controller.abort()),
        /abort/i,
    );
    assert.equal(minimized, 1);
});
