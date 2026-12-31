import assert from 'node:assert/strict';
import test from 'node:test';
import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { connect, program, start } from './computer.mjs';

async function stub(t, body) {
    const dir = await mkdtemp(join(tmpdir(), 'voxt-computer-'));
    t.after(() => rm(dir, { recursive: true, force: true }));
    const path = join(dir, 'helper.mjs');
    await writeFile(path, '#!' + process.execPath + '\n' + body, { mode: 0o700 });
    return path;
}

test('only fixed control actions; field contents stay literal', async () => {
    const app = 'com.apple.Safari';
    const value = '"); throw Error("unexpected"); //';
    let stored = '';
    const target = {
        getAccessibilityTree: () =>
            '- [e1] AXTextField focused valueWritable=true "To" = ' + JSON.stringify(stored) + ' selection=[0,0]',
        setValue: (id, input) => {
            assert.equal(id, 'e1');
            stored = input;
        },
    };
    const code = program({ app, action: 'fill', value, element: 'e1' }, { app, tree: target.getAccessibilityTree() });
    await runFill(code, target);
    assert.equal(stored, value);
    assert.throws(() => program({ app: '/tmp/app', action: 'read' }));
    assert.throws(() => program({ app, action: 'shell' }));
    for (const id of ['com.google.Chrome', 'com.google.chrome.beta', 'com.microsoft.edgemac.Beta', 'com.brave.Browser.nightly', 'company.thebrowser.Browser', 'org.chromium.Chromium', 'com.vivaldi.Vivaldi', 'com.operasoftware.OperaGX'])
        assert.throws(() => program({ app: id, action: 'read' }), /isolated/);
    for (const id of ['dev.hehehai.voxtnew', 'dev.hehehai.VoxtNew.helper', 'com.deepseek.dsh', 'com.apple.systempreferences', 'com.apple.SystemPreferences', 'com.apple.SecurityAgent'])
        assert.throws(() => program({ app: id, action: 'read' }), /Tasks cannot use/);
});

test('missing component, timeout and cancellation reject only the current call', async (t) => {
    const path = await stub(t, 'process.stdin.resume();');
    // Node runs the stub, as Electron runs the CLI script: also where a script cannot run itself.
    const run = (cli, timeout, signal) => start([process.execPath, cli], timeout).run('test', 'Test', () => false, signal);
    await assert.rejects(run(path + '.missing', 2000, new AbortController().signal), /unavailable/);
    await assert.rejects(run(path, 50, new AbortController().signal), /unavailable/);
    const controller = new AbortController();
    const pending = run(path, 5000, controller.signal);
    controller.abort();
    await assert.rejects(pending, /cancelled/);
});

test('forward only explicit app consent, never a persistent grant', async (t) => {
    const path = await stub(
        t,
        `
    import {createInterface} from 'node:readline';
    if (process.env.ELECTRON_RUN_AS_NODE !== '1' || process.env.DSH_CUA_CONSENT !== 'elicit' || process.env.VOXT_TASK_KEY) process.exit(1);
    const send = data => console.log(JSON.stringify(data));
    let id, prompt;
    createInterface({input:process.stdin}).on('line', line => {
      const msg = JSON.parse(line);
      if (msg.method === 'initialize' || msg.params?.name === 'cua_get_api_reference') send({id:msg.id, result:{}});
      if (msg.params?.name === 'cua_run_code') {
        id=msg.id;
        prompt = {method:'elicitation/create',params:{
          message:'Allow computer use to launch if needed, read, capture, and control Safari?',
          requestedSchema:{properties:{decision:{enum:['Allow for this session','Always allow','Deny']}}}
        }};
        send({id:42,...prompt});
      }
      if (msg.id === 42 && msg.result?.action === 'decline') return send({id:43,...prompt});
      if ([42,43].includes(msg.id) && msg.result) send({id,result:{content:[{type:'text',text:msg.result.content?.decision ?? msg.result.action}]}});
    });`,
    );
    const client = start([process.execPath, path]);
    t.after(() => client.close());
    for (const allow of [false, true]) {
        let asks = 0;
        const pending = client.run(
            'test',
            'Test',
            async (question) => {
                asks++;
                assert.match(question, /^voxt-session:.*Safari/);
                return allow;
            },
            new AbortController().signal,
        );
        if (allow) assert.equal(await pending, 'Allow for this session');
        else await assert.rejects(pending, /access declined/);
        assert.equal(asks, 1);
    }
});

async function runFill(code, target) {
    const AsyncFunction = Object.getPrototypeOf(async () => {}).constructor;
    return new AsyncFunction('cua', 'inspect', code)({ getApp: () => target }, () => {});
}

test('refuse unfocused fields and detect silently ignored writes', async () => {
    const app = 'com.apple.Safari';
    let focused = false;
    let writes = 0;
    const target = {
        getAccessibilityTree: () =>
            '- [13] AXTextArea ' + (focused ? 'focused ' : '') + 'valueWritable=true "Body" value="" selection=[0,0]',
        performAction: (...args) => assert.deepEqual(args, ['13', 'AXTextArea.AXFocused.Set', true]),
        setValue: () => writes++,
    };
    const code = program({ app, action: 'fill', value: 'Tuesday', element: '13' }, { app, tree: target.getAccessibilityTree() });
    await assert.rejects(runFill(code, target), /did not receive focus/);
    assert.equal(writes, 0);
    focused = true;
    await assert.rejects(runFill(code, target), /Could not verify/);
    assert.equal(writes, 1);
});

test('bind invocation to the last app, window and control, including after approval', async () => {
    const app = 'com.apple.Safari';
    const args = { app, action: 'invoke', element: '7' };
    const tree = '- [0] AXWindow "Compose"\n  - [7] AXButton "Preview"';
    assert.throws(() => program(args), /Read this app/);
    assert.throws(() => program(args, { app: 'com.apple.mail', tree }), /Read this app/);
    const code = program(args, { app, tree });
    let calls = 0;
    const check = (actual) => runFill(code, { getAccessibilityTree: () => actual, invoke: () => calls++ });
    for (const [from, to] of [['Compose', 'Other'], ['Preview', 'Send'], ['AXButton', 'AXLink'], ['7', '8']])
        await assert.rejects(check(tree.replace(from, to)), /Read the app again/);
    assert.equal(calls, 0);
    await check(tree);
    assert.equal(calls, 1);
});

test('refuse a replacement field that reuses the same ID while acquiring focus', async () => {
    const app = 'com.apple.mail';
    const tree = '- [7] AXTextField valueWritable=true "To" value=""';
    const code = program({ app, action: 'fill', element: '7', value: 'test' }, { app, tree });
    let current = tree;
    let writes = 0;
    await assert.rejects(runFill(code, {
        getAccessibilityTree: () => current,
        performAction: () => { current = tree.replace('To', 'Body').replace('valueWritable', 'focused valueWritable'); },
        setValue: () => writes++,
    }), /Control changed/);
    assert.equal(writes, 0);
});

test('a named browser turn cannot target another app or continue after a refusal', () => {
    assert.throws(() => program({ app: 'org.example.Notes', action: 'read' }, undefined, { stopped: true }), /new user request/);
    for (const app of ['com.apple.Safari', 'org.mozilla.firefox']) {
        const read = (target, turn) => program({ app: target, action: 'read' }, undefined, turn);
        assert.throws(() => read(app, {}), /explicitly requested/);
        assert.match(read(app, { app }), /getAccessibilityTree/);
        for (const other of ['com.apple.Safari', 'org.mozilla.firefox', 'com.apple.mail', 'com.google.Chrome']) {
            if (other !== app) assert.throws(() => read(other, { app }), /explicitly requested/);
        }
        assert.throws(() => read(app, { app, stopped: true }), /new user request/);
    }
});

test('ending the turn invalidates pending Mac approvals before the helper can run', { timeout: 3000 }, async t => {
    const dir = await mkdtemp(join(tmpdir(), 'voxt-approval-'));
    t.after(() => rm(dir, { recursive: true, force: true }));
    for (const [pkg, name] of [['tools', 'defineTool'], ['scope', 'scopeTarget']]) {
        const lib = join(dir, 'dsh-' + pkg, 'lib');
        await mkdir(lib, { recursive: true });
        await writeFile(join(lib, 'index.js'), 'exports.' + name + ' = x => x;');
    }
    let tool, reply = true, refuse = false;
    const turn = {};
    const end = await connect({
        effect() {},
        tools: { register(t) { if (t.name === 'voxt_computer') tool = t; } },
        async waterfall() {
            if (refuse) return 'rejected';
            await end();
            return reply ? 'allowed-once' : new Promise(() => {});
        },
    }, [join(dir, 'missing-helper'), '', join(dir, 'sdk/lib/cli.js')], {}, turn);
    for (reply of [true, false]) {
        turn.stopped = false; // new turn
        await assert.rejects(tool.execute({ action: 'read', app: 'org.example.Notes' }, {
            agent: { session: { header: {} } }, callId: 'pending', signal: new AbortController().signal,
        }), /Task ended/);
        assert.equal(turn.busy, false);
    }
    // The user refuses this step. Others may still be asked for.
    refuse = true;
    turn.stopped = false;
    await assert.rejects(tool.execute({ action: 'read', app: 'org.example.Notes' }, {
        agent: { session: { header: {} } }, callId: 'refused', signal: new AbortController().signal,
    }), /The user declined this step/);
    assert.equal(turn.stopped, false);
});
