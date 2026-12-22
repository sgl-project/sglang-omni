import assert from 'node:assert/strict';
import test from 'node:test';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { program, start } from './computer.mjs';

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
    const code = program({ app, action: 'fill', value, element: 'e1' });
    let stored = '';
    const target = {
        getAccessibilityTree: () =>
            '- [e1] AXTextField focused valueWritable=true "To" = ' + JSON.stringify(stored) + ' selection=[0,0]',
        setValue: (id, input) => {
            assert.equal(id, 'e1');
            stored = input;
        },
    };
    await runFill(code, target);
    assert.equal(stored, value);
    assert.throws(() => program({ app: '/tmp/app', action: 'read' }));
    assert.throws(() => program({ app, action: 'shell' }));
});

test('missing component, timeout and cancellation reject only the current call', async (t) => {
    const path = await stub(t, 'process.stdin.resume();');
    const run = (cli, timeout, signal) => start(cli, timeout).run('test', 'Test', () => false, signal);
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
    if (process.env.DSH_CUA_CONSENT !== 'elicit' || process.env.VOXT_TASK_KEY) process.exit(1);
    const send = data => console.log(JSON.stringify(data));
    let id;
    createInterface({input:process.stdin}).on('line', line => {
      const msg = JSON.parse(line);
      if (msg.method === 'initialize' || msg.params?.name === 'cua_get_api_reference') send({id:msg.id, result:{}});
      if (msg.params?.name === 'cua_run_code') {
        id=msg.id;
        send({id:42,method:'elicitation/create',params:{
          message:'Allow computer use to launch if needed, read, capture, and control Safari?',
          requestedSchema:{properties:{decision:{enum:['Allow for this session','Always allow','Deny']}}}
        }});
      }
      if (msg.id === 42 && msg.result) send({id,result:{content:[{type:'text',text:msg.result.content?.decision ?? msg.result.action}]}});
    });`,
    );
    const client = start(path);
    t.after(() => client.close());
    for (const allow of [false, true]) {
        const result = await client.run(
            'test',
            'Test',
            async (question) => {
                assert.match(question, /^voxt-session:.*Safari/);
                return allow;
            },
            new AbortController().signal,
        );
        assert.equal(result, allow ? 'Allow for this session' : 'decline');
    }
});

async function runFill(code, target) {
    const AsyncFunction = Object.getPrototypeOf(async () => {}).constructor;
    return new AsyncFunction('cua', 'inspect', code)({ getApp: () => target }, () => {});
}

test('refuse unfocused fields and detect silently ignored writes', async () => {
    const code = program({ app: 'com.apple.Safari', action: 'fill', value: 'Tuesday', element: '13' });
    let focused = false;
    let writes = 0;
    const target = {
        getAccessibilityTree: () =>
            '- [13] AXTextArea ' + (focused ? 'focused ' : '') + 'valueWritable=true "Body" value="" selection=[0,0]',
        performAction: (...args) => assert.deepEqual(args, ['13', 'AXTextArea.AXFocused.Set', true]),
        setValue: () => writes++,
    };
    await assert.rejects(runFill(code, target), /did not receive focus/);
    assert.equal(writes, 0);
    focused = true;
    await assert.rejects(runFill(code, target), /Could not verify/);
    assert.equal(writes, 1);
});
