import { makeTasks } from './task.mjs';

const tasks = makeTasks(chrome);
const protocol = 2; // the host must speak the same
let port, failed = false;

// Only the user starts this, with Connect in the popup. It holds until Chrome quits.
async function connect() {
    if (port) return;
    failed = false;
    // This Chrome's name for Voxt. It is not an account of any site.
    let { account } = await chrome.storage.local.get('account');
    if (!account) await chrome.storage.local.set({ account: account = crypto.randomUUID() });
    if (port) return;
    const current = port = chrome.runtime.connectNative('dev.voxt.chrome_bridge');
    current.onDisconnect.addListener(() => {
        const error = chrome.runtime.lastError;
        if (port !== current) return;
        port = undefined;
        failed = !!error;
        void tasks.disconnect();
    });
    current.onMessage.addListener(async (message) => {
        if (port !== current) return;
        const reply = await tasks.request(message);
        if (port === current) current.postMessage(reply);
    });
    current.postMessage({ ok: true, version: protocol, account });
}

async function popup({ action }) {
    if (action === 'connect') await connect();
    if (action === 'disconnect') {
        const old = port;
        port = undefined;
        old?.disconnect();
        await tasks.disconnect();
    }
    if (action === 'stop') await tasks.stop();
    return { ...tasks.state(), connected: !!port, failed };
}

chrome.runtime.onMessage.addListener((message, sender, reply) => {
    if (sender.id !== chrome.runtime.id) return;
    if (sender.url === chrome.runtime.getURL('popup.html') && !sender.tab) {
        popup(message).then(reply, () => reply({ failed: true }));
        return true;
    }
    void tasks.used(message, sender);
});
chrome.tabs.onRemoved.addListener((id) => tasks.removed(id));
chrome.tabs.onUpdated.addListener((id, info) => tasks.changed(id, info));
chrome.windows.onFocusChanged.addListener((id) => tasks.left(id));
chrome.tabs.onActivated.addListener(({ windowId, tabId }) => tasks.left(windowId, tabId));
