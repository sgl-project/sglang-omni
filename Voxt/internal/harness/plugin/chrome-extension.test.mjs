import assert from 'node:assert/strict';
import childProcess, { execFileSync, spawn } from 'node:child_process';
import { chmodSync, mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:https';
import { createConnection } from 'node:net';
import { join } from 'node:path';
import test from 'node:test';
import { launch, registerBrowser, taskBrowser } from './browser.mjs';
import { extensionDriver } from './browser-extension.mjs';
import { acts } from './browser-page.mjs';

// The real extension and the real host in a Chrome of its own, without a window and with a profile that is thrown away.
const voxt = join(import.meta.dirname, '../../..'), chromePath = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const flags = ['--headless=new', '--use-mock-keychain', '--password-store=basic', '--ignore-certificate-errors'];
const real = { skip: process.env.VOXT_TEST_CHROME !== '1', timeout: 120000 };
const a = 'https://a.example', b = 'https://b.example';
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

const pages = {
    '/': `<title>Inbox</title><h1>Inbox</h1>3 unread<a href="/mail/1">First</a><a href="https://b.example/">Elsewhere</a>
        <button onclick="document.body.append(' archived')">Archive</button><div role=tab tabindex=0 onclick="document.body.append(' switched')">Other</div>
        <input aria-label=Search name=q><select aria-label=Sort><option>New<option>Old</select>`,
    '/mail/1': '<title>Mail</title>Hello',
    '/list': `<title>List</title><div id=l></div><div id=end>.</div><script>let n = 0;
        const add = () => { for (let i = 0; i < 10; i++) { const d = document.createElement('div'); d.style.height = '20px'; d.textContent = 'row ' + n++; l.append(d); } };
        add(); new IntersectionObserver(([e]) => { if (e.isIntersecting && n < 20) add(); }).observe(end);</script>`,
    '/skipped': `<title>Skipped</title><style>.row { content-visibility: auto; cursor: pointer } .shut { content-visibility: hidden }</style>
        <div class=row onclick="this.append(' opened')">Ann: lunch</div><div style="height: 5000px"></div><div class=row>Bob: plan</div><div class=shut>not shown</div>`,
    '/compose': `<title>Compose</title><form action="/sent"><input name=from value="me@a.example"><input name=to value="you@b.example"><input name=subject value=Plan>
        <textarea name=body>Text</textarea><button formtarget=_blank>Send</button></form>`,
    '/new': '<title>New</title><form action="/mail/1" target=_blank><button>Go on</button></form>',
    '/other': '<title>Other</title><base target=_blank><form action="/sent" target=other><button name=n>Go on</button></form>',
    '/base': '<title>Base</title><base target=_BLANK><form action="/sent"><button>Go on</button></form>',
    '/inner': `<title>Inner</title><iframe src="/list"></iframe>`,
    '/shadow': `<title>Shadow</title><div id=host></div><script>host.attachShadow({ mode: 'open' }).innerHTML = '<iframe src="/list"></iframe>'</script>`,
    '/outer': `<title>Outer</title><iframe src="https://b.example/list" onload="this.focus()"></iframe>`,
    '/frame': '<title>Frame</title><iframe name=inside></iframe><form action="/sent" target=inside><button>Go on</button></form>',
    '/long': `<title>Long</title><form><input name=from value="me@a.example"><input name=to value="you@b.example"><textarea name=body></textarea><button>Send</button></form>
        <script>document.querySelector('textarea').value = 'x'.repeat(5 << 20)</script>`,
    '/moving': '<title>Moving</title><button>Archive</button><script>setTimeout(() => location.reload(), 1500)</script>',
    '/login': '<title>Login</title>Sign in<input type=password>',
    '/saves': `<title>Saves</title><p id=saved></p><input aria-label=Title oninput="saved.append('title ')"><div role=textbox contenteditable=true aria-label=Document></div>
        <textarea aria-label=Notes></textarea><button role=switch aria-label=Public aria-checked=false>x</button><input type=checkbox aria-label=Weekly>
        <form role=search><input aria-label=Suche></form><form><input aria-label=City><input aria-label=Nummer><button>Senden</button></form>
        <form action=/entfernen><input name=x aria-label=Grund><button>Weiter</button></form>
        <script>document.querySelector('textarea').addEventListener('input', () => saved.append('notes '))</script>`,
    '/event': `<title>Event</title><form action="/sent">New event<input aria-label=Name><input aria-label=Place><textarea aria-label=Notes></textarea>
        <input type=password aria-label=Password value=hunter2><button>Create</button></form>`,
    '/sent': '<title>Sent</title>Sent',
};

async function setup(t) {
    const home = realpathSync(mkdtempSync('/tmp/vx-')), original = process.env.HOME, profile = join(home, 'profile');
    const undo = [() => rmSync(home, { recursive: true, force: true, maxRetries: 5 }), () => { process.env.HOME = original; }];
    t.after(async () => { for (const one of undo.reverse()) await one(); });
    execFileSync('/usr/bin/openssl', ['req', '-x509', '-newkey', 'rsa:2048', '-nodes', '-days', '1', '-subj', '/CN=a.example', '-keyout', join(home, 'key'), '-out', join(home, 'cert')], { stdio: 'ignore' });
    const requests = [];
    const server = createServer({ key: readFileSync(join(home, 'key')), cert: readFileSync(join(home, 'cert')) }, (req, res) => {
        const path = req.url.split('?')[0];
        if (path !== '/favicon.ico') requests.push(req.headers.host + path);
        if (path === '/away') return res.writeHead(302, { Location: b + '/' }).end();
        res.setHeader('Content-Type', 'text/html; charset=utf-8');
        res.end('<!doctype html>' + (pages[path] ?? ''));
    });
    await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
    undo.push(() => { server.closeAllConnections(); server.close(); });
    const resolver = '--host-resolver-rules=MAP *.example 127.0.0.1:' + server.address().port;
    // The host is built with the Go cache of the user, not of this home.
    const built = join(home, 'host'), env = { ...process.env, CGO_ENABLED: '0', GOCACHE: process.env.GOCACHE ?? execFileSync('go', ['env', 'GOCACHE'], { encoding: 'utf8' }).trim(), GOFLAGS: '-modcacherw' };
    process.env.HOME = home;

    const child = spawn(chromePath, [...flags, '--user-data-dir=' + profile, '--remote-debugging-pipe', '--enable-unsafe-extension-debugging',
        '--no-first-run', '--disable-sync', '--disable-background-networking', '--window-size=900,700', resolver, 'about:blank'],
    { stdio: ['ignore', 'ignore', 'ignore', 'pipe', 'pipe'], env: { HOME: home, PATH: process.env.PATH, TMPDIR: process.env.TMPDIR } });
    const exited = new Promise((resolve) => child.once('exit', resolve));
    let next = 0, buffer = '';
    const calls = new Map();
    child.stdio[3].on('error', () => {});
    child.stdio[4].setEncoding('utf8').on('data', (chunk) => {
        buffer += chunk;
        for (let i; (i = buffer.indexOf('\0')) >= 0; buffer = buffer.slice(i + 1)) {
            const message = JSON.parse(buffer.slice(0, i));
            calls.get(message.id)?.(message);
        }
    });
    const cdp = (method, params = {}, sessionId) => new Promise((resolve, reject) => {
        calls.set(++next, (message) => message.error ? reject(Error(method + ': ' + message.error.message)) : resolve(message.result));
        child.stdio[3].write(JSON.stringify({ id: next, method, params, sessionId }) + '\0');
    });
    undo.push(async () => {
        cdp('Browser.close').catch(() => {});
        const timer = setTimeout(() => child.kill('SIGKILL'), 3000);
        await exited;
        clearTimeout(timer);
    });
    const { id } = await cdp('Extensions.loadUnpacked', { path: join(voxt, 'chrome-extension') });
    execFileSync('go', ['build', '-ldflags', '-X main.extensionID=' + id, '-o', built, './cmd/voxt-chrome-host'], { cwd: voxt, env });
    chmodSync(built, 0o700);
    mkdirSync(join(profile, 'NativeMessagingHosts'), { recursive: true });
    writeFileSync(join(profile, 'NativeMessagingHosts/dev.voxt.chrome_bridge.json'),
        readFileSync(join(voxt, 'cmd/voxt-chrome-host/manifest.json.in'), 'utf8').replace('HOST_PATH', built).replace('EXTENSION_ID', id));
    const evaluate = async (session, expression) => {
        const { result, exceptionDetails } = await cdp('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true, userGesture: true }, session);
        if (exceptionDetails) throw Error(exceptionDetails.exception?.description ?? exceptionDetails.text);
        return result.value;
    };
    const attach = async (targetId) => (await cdp('Target.attachToTarget', { targetId, flatten: true })).sessionId;
    // The user's own tab. Their click on Connect in the popup, which no page and no worker can make.
    const { targetInfos } = await cdp('Target.getTargets');
    const mine = await attach(targetInfos.find((one) => one.type === 'page').targetId);
    await cdp('Page.navigate', { url: a + '/mail/1' }, mine);
    const worker = await attach(targetInfos.find((one) => one.type === 'service_worker' && one.url.includes(id)).targetId);
    async function popup(button) {
        await evaluate(worker, 'chrome.action.openPopup()');
        const target = async () => (await cdp('Target.getTargets')).targetInfos.find((one) => one.url.endsWith('popup.html'));
        const session = await attach((await until(target)).targetId);
        await until(() => evaluate(session, 'document.getElementById("connect").textContent'));
        await evaluate(session, `document.getElementById(${JSON.stringify(button)}).click()`);
        await sleep(300);
        await evaluate(session, 'window.close()').catch(() => {});
        await until(async () => !await target());
    }
    const bridge = join(home, 'Library/Application Support/Voxt/ChromeBridge');
    const control = (order) => new Promise((resolve, reject) => {
        const token = readFileSync(join(bridge, 'control'), 'utf8');
        const socket = createConnection(join(bridge, 'bridge.sock'), () => socket.write(JSON.stringify({ token, ...order }) + '\n'));
        socket.setEncoding('utf8').once('data', (data) => { socket.destroy(); resolve(JSON.parse(data)); }).on('error', reject);
    });
    const windows = async () => JSON.parse(await evaluate(worker, 'chrome.windows.getAll({ populate: true }).then(JSON.stringify)'));
    // The page of the task that shows this address.
    const page = async (url) => attach((await until(async () => (await cdp('Target.getTargets')).targetInfos.find((one) => one.type === 'page' && one.url === url))).targetId);
    return { cdp, evaluate, popup, worker, mine, control, requests, resolver, windows, page };
}

async function until(look, wait = 5000) {
    for (const end = Date.now() + wait; ; await sleep(50)) {
        const found = await look();
        if (found) return found;
        if (Date.now() > end) throw Error('It did not happen: ' + look);
    }
}

// What a task does on the pages of a site, whichever way it drives Chrome. allow is the user's answer to each step.
// Chrome does not draw a page behind another tab: then a read says that more can be there.
async function pageCases(browser, allow, signal, behind) {
    const run = async (action, path, more = {}, review = null, was) => {
        await allow();
        return browser.run({ action, url: a + path, ...more }, signal, review, was);
    };
    const read = async (path) => {
        await run('open', path);
        return JSON.parse(await run('read', path));
    };
    const at = (page, label) => ({ element: page.controls.find((c) => c[2] === label)[0], label });
    const act = async (page, action, path, label, more) => {
        const args = { action, url: a + path, changes: 'no', ...at(page, label), ...more };
        const control = await browser.control(new URL(args.url), args, signal);
        return { control, result: await run(action, path, args, null, { control }) };
    };
    let page = await read('/');
    assert.match(page.text, /3 unread/);
    assert.deepEqual(page.links, [['First', '/mail/1']], 'no link to another site');
    assert.equal(page.incomplete, behind);
    let step = await act(page, 'click', '/', 'Archive');
    assert.deepEqual([step.control.acts, step.control.sure], [true, false]);
    page = JSON.parse(await run('read', '/'));
    assert.match(page.text, /archived/);
    step = await act(page, 'click', '/', 'Other');
    assert.deepEqual([step.control.acts, step.control.harmless, step.control.sure], [false, true, true]);
    page = JSON.parse(await run('read', '/'));
    assert.match(page.text, /switched/);
    assert.match((await act(page, 'fill', '/', 'Search', { value: 'plan' })).result, /^Filled/);
    page = JSON.parse(await run('read', '/'));
    assert.match((await act(page, 'fill', '/', 'Sort', { value: 'Old' })).result, /^Selected/);

    // What a page can save as it is typed is told apart from a form that is sent and from a search.
    page = await read('/saves');
    const facts = async (label, action, more) => {
        const seen = await browser.control(new URL(a + '/saves'), { action, url: a + '/saves', ...at(page, label), ...more }, signal);
        return ['acts', 'submits', 'secret', 'harmless', 'sure', 'saves'].filter((name) => seen[name]).join(' ');
    };
    for (const changes of ['yes', 'no']) {
        for (const label of ['Title', 'Notes', 'Document']) assert.match(await facts(label, 'fill', { value: 'x', changes }), /saves$/, label);
        for (const label of ['Suche', 'City']) assert.equal(await facts(label, 'fill', { value: 'x', changes }), 'harmless sure', label);
        assert.equal(await facts('Nummer', 'fill', { value: '4242 4242 4242 4242', changes }), 'secret harmless sure', 'a card number in any language');
        assert.match(await facts('Weiter', 'click', { changes }), /submits/);
    }
    assert.equal(await facts('Public', 'click', { changes: 'no' }), '');
    assert.equal(await facts('Weekly', 'click', { changes: 'no' }), 'harmless', 'a tick that no button sends');

    page = await read('/skipped');
    assert.match(page.text, /Ann: lunch[^]*Bob: plan/, 'what Chrome would draw only on the screen');
    assert.doesNotMatch(page.text, /not shown/);
    await act(page, 'click', '/skipped', 'Ann: lunch');
    assert.match(JSON.parse(await run('read', '/skipped')).text, /lunch opened/);

    await run('open', '/list');
    if (behind) assert.equal(JSON.parse(await run('read', '/list')).incomplete, true);
    else await until(async () => /row 19/.test(await run('read', '/list')), 10000); // a list that grows as it is drawn
    // The message on the card is the one that is sent, and the result shows in the same page.
    page = await read('/compose');
    const send = { action: 'click', url: a + '/compose', ...at(page, 'Send') };
    const review = await browser.preview(send);
    assert.deepEqual(JSON.parse(review), { from: 'me@a.example', to: 'you@b.example', cc: '', bcc: '', subject: 'Plan', body: 'Text' });
    assert.equal(await run('click', '/compose', send, review.replace('Text', 'Other')), false);
    assert.match(await run('click', '/compose', send, review), /The page is now at https:\/\/a\.example\/sent/);

    // Whatever window a form asks for, its result shows where the task sees it. A frame of the page is seen too.
    for (const path of ['/new', '/other', '/base']) {
        page = await read(path);
        assert.match((await act(page, 'click', path, 'Go on')).result, /The page is now at/, path);
    }
    page = await read('/frame');
    assert.doesNotMatch((await act(page, 'click', '/frame', 'Go on')).result, /The page is now at/);
    page = await read('/long');
    assert.equal(await browser.preview({ action: 'click', url: a + '/long', ...at(page, 'Send') }), false);

    // Another document in its place, before the click gets there.
    page = await read('/moving');
    await sleep(behind ? 2700 : 1700); // its timer is late behind another tab
    await assert.rejects(run('click', '/moving', at(page, 'Archive')), /latest read|changed/);
    // Whether a page asks to sign in is for the model to see. The password stays out of the read, whatever the page is.
    page = JSON.parse(await run('open', '/login').then(() => run('read', '/login', {}, null, {})));
    assert.match(page.password, /use sign_in with https:\/\/a\.example\/login/);
    page = await read('/event');
    assert.match(page.text, /New event/);
    assert.ok(page.controls.some((c) => c[2] === 'Notes') && !page.controls.some((c) => c[2] === 'Password'));
    assert.doesNotMatch(JSON.stringify(page), /hunter2/);
    assert.match((await act(page, 'fill', '/event', 'Name', { value: 'Lunch' })).result, /^Filled/);
    assert.match(await run('open', '/away'), /b\.example.*not read|moved away/);
    await assert.rejects(run('read', '/away'), /changed|site/);
}

test('the same pages work in Voxt’s browser and in the user’s Chrome', real, async (t) => {
    const s = await setup(t), signal = AbortSignal.timeout(90000);
    const start = childProcess.spawn;
    t.mock.method(childProcess, 'spawn', (file, args, options) => start(file, [...new Set([...flags, s.resolver, ...args])], options));
    const isolated = await launch(false, undefined, { id: 'once:one', hosts: ['a.example'] });
    t.after(isolated.close);
    await pageCases(isolated, () => {}, signal);

    await assert.rejects(extensionDriver('session-one', a), /not connected/, 'nothing works before Connect');
    await s.popup('connect');
    const { account } = await until(() => s.control({ method: 'status' }).catch(() => {}));
    const driver = await extensionDriver('session-one', a), browser = taskBrowser(driver, false, ['a.example'], true);
    t.after(browser.close);
    assert.equal(driver.account, 'chrome:' + account);
    s.requests.length = 0;
    await assert.rejects(browser.run({ action: 'open', url: a + '/' }, signal), /did not allow/);
    assert.deepEqual(s.requests, []);
    assert.equal((await s.windows()).length, 1);
    const allow = async () => assert.equal((await s.control({ method: 'grant', session: 'session-one', origin: a, account })).ok, true);
    await pageCases(browser, allow, signal, true);
});

test('Voxt keeps to its own tabs, to the sites and steps it was granted, and out of the user’s way', real, async (t) => {
    const s = await setup(t);
    await s.popup('connect');
    const { account } = await until(() => s.control({ method: 'status' }).catch(() => {}));
    let session = 'session-one';
    const grant = (origin) => s.control({ method: 'grant', session, origin, account });
    const drive = async (origin) => {
        const driver = await extensionDriver(session, origin);
        t.after(driver.close);
        await grant(origin);
        return driver;
    };
    const read = (driver, url) => driver.call('read', [{ url, account: true, plain: false }]);
    const press = (driver, { stamp, page }, url) => driver.call('act', [{
        url, stamp, id: page.controls.find((c) => c.label === 'Archive').id, name: 'Archive', action: 'click', words: acts.source, harmless: false, value: null, review: null, approved: null,
    }]);
    const [before] = await s.windows();
    const one = await drive(a), two = await drive(b);
    await one.open(a + '/');
    await two.open(b + '/');
    let { ok: seen } = await read(one, a + '/');
    assert.match(seen.page.text, /3 unread/);
    assert.match((await read(two, b + '/')).ok.page.text, /3 unread/);
    assert.equal((await one.where()).hidden, true, 'it tells that Chrome does not draw this tab');
    const all = await s.windows();
    assert.equal(all.length, 1);
    assert.deepEqual(all[0].tabs.map((tab) => [tab.url, tab.active, tab.groupId]), [[a + '/mail/1', true, -1], [a + '/', false, -1], [b + '/', false, -1]]);

    // Only what was granted, and only for as long.
    const other = await extensionDriver(session, 'https://c.example');
    await assert.rejects(other.open('https://c.example/'), /did not allow/);
    await assert.rejects(one.open(b + '/list'), /refused/);
    assert.deepEqual(s.requests.filter((r) => /^c|list/.test(r)), []);
    await s.control({ method: 'end', session });
    await assert.rejects(read(one, a + '/'), /did not allow/);
    await assert.rejects(press(one, seen, a + '/'), /did not allow/);
    assert.equal((await one.call('facts', [{ url: a + '/', stamp: seen.stamp, id: '2', action: 'click', words: 'Archive' }])).ok.acts, true);
    await grant(a);

    // A redirect is told by its site alone.
    await one.open(a + '/away');
    assert.equal((await one.where()).href, b + '/');
    assert.deepEqual(await read(one, b + '/'), { error: 'Another site' });

    // Another document at the same address does not get the click.
    await one.open(a + '/');
    ({ ok: seen } = await read(one, a + '/'));
    const shown = await s.page(a + '/');
    const says = () => s.evaluate(shown, 'document.body.innerText');
    await s.cdp('Page.reload', {}, shown);
    await until(async () => await s.evaluate(shown, 'document.readyState') === 'complete');
    assert.equal((await press(one, seen, a + '/')).error, 'Another page');

    // The user takes the page over by using it.
    const front = (tab) => s.evaluate(s.worker, `chrome.tabs.update(${tab}, { active: true })`).then(() => sleep(200));
    await front(all[0].tabs[1].id);
    ({ ok: seen } = await read(one, a + '/'));
    assert.equal((await one.where()).paused, false, 'they can watch');
    const mouse = async (x, y) => {
        for (const type of ['mousePressed', 'mouseReleased']) await s.cdp('Input.dispatchMouseEvent', { type, x, y, button: 'left', clickCount: 1 }, shown);
    };
    // The button is in a closed shadow root: found as the debugger sees it, and pressed where it is.
    const goOn = async () => {
        await sleep(300);
        const everyNode = (node) => [node, ...[...node.children ?? [], ...node.shadowRoots ?? []].flatMap(everyNode)];
        const { root } = await s.cdp('DOM.getDocument', { depth: -1, pierce: true }, shown);
        const button = everyNode(root).find((node) => node.nodeName === 'BUTTON' && node.children?.some((n) => ['Continue', '继续'].includes(n.nodeValue)));
        const { model: { content } } = await s.cdp('DOM.getBoxModel', { backendNodeId: button.backendNodeId }, shown);
        await mouse((content[0] + content[4]) / 2, (content[1] + content[5]) / 2);
        await until(async () => !(await one.where()).paused);
    };
    await mouse(5, 5);
    await assert.rejects(press(one, seen, a + '/'), /paused/);
    assert.equal((await one.where()).paused, true);
    await assert.rejects(two.call('settled'), /paused/, 'all pages of the task are theirs');
    await goOn();
    assert.equal((await press(one, seen, a + '/')).error, 'Another page', 'what it read before no longer holds');
    await mouse(5, 5);
    await until(async () => (await one.where()).paused);
    await front(before.tabs[0].id);
    assert.equal((await one.where()).paused, false, 'they went to a tab of their own');
    await front(all[0].tabs[1].id);
    ({ ok: seen } = await read(one, a + '/'));
    assert.doesNotMatch(await says(), /archived/);
    assert.match((await press(one, seen, a + '/')).ok, /Clicked/);
    assert.match(await says(), /archived/);

    // Also in a frame of the page, whose events the page does not hear.
    for (const path of ['/inner', '/shadow', '/outer']) {
        await one.open(a + path);
        await one.call('settled');
        await sleep(200);
        assert.equal((await one.where()).paused, false, path);
        await mouse(60, 60);
        if (path === '/shadow') await mouse(60, 60); // the first one tells that there is a frame
        await until(async () => (await one.where()).paused);
        await goOn();
    }
    await one.open(a + '/');
    await front(before.tabs[0].id);

    // Revoked at once, and what the user has there stays.
    await s.evaluate(s.worker, `chrome.tabs.create({ url: '${a}/sent', active: false })`);
    // The page is busy, so that the read cannot end before that.
    void s.evaluate(shown, 'for (const end = Date.now() + 1500; Date.now() < end;); 0').catch(() => {});
    await sleep(50);
    const running = read(one, a + '/').then(() => 'read', () => 'refused');
    await sleep(100);
    await s.control({ method: 'revoke', session });
    assert.equal(await running, 'refused');
    await assert.rejects(one.where(), /closed/);
    await until(async () => (await s.windows()).flatMap((w) => w.tabs).length === before.tabs.length + 1);
    assert.deepEqual((await s.windows()).flatMap((w) => w.tabs.map((tab) => tab.url)).sort(), [a + '/mail/1', a + '/sent']);
    assert.equal((await grant(a)).ok, false);

    // Stop in the popup holds for the rest of the turn.
    const again = await drive(a);
    await again.open(a + '/');
    await s.popup('stop');
    await assert.rejects(again.open(a + '/'), /closed this page/);
    assert.equal((await s.windows()).flatMap((w) => w.tabs).length, before.tabs.length + 1);

    // Another task, and the user goes to its tab.
    session = 'session-two';
    const last = await drive(a);
    await last.open(a + '/');
    ({ ok: seen } = await read(last, a + '/'));
    await front((await s.windows())[0].tabs.at(-1).id);
    assert.match((await read(last, a + '/')).ok.page.text, /unread/);
    await last.close();
    await sleep(300);
    assert.deepEqual((await s.windows())[0].tabs.map((tab) => [tab.url, tab.active]), [[a + '/mail/1', false], [a + '/sent', false], [a + '/', true]], 'a page that the user went to is left to them');
    await s.popup('connect'); // it says Disconnect now
    await assert.rejects(extensionDriver(session, a), /not connected/);
});
