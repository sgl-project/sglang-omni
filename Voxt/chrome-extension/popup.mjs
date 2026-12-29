const byId = id => document.getElementById(id);
const message = key => chrome.i18n.getMessage(key);
for (const el of document.querySelectorAll('[data-i18n]')) el.textContent = message(el.dataset.i18n);
document.documentElement.lang = chrome.i18n.getUILanguage();

byId('extensionId').textContent = chrome.runtime.id;
let state = {}, grants, sequence = 0, requesting;
const button = byId('connect');
const showError = () => {
    byId('error').textContent = message('error');
    byId('error').hidden = false;
};

async function refresh(action = 'status', approval) {
    const ticket = ++sequence;
    const next = await chrome.runtime.sendMessage({ action, approval });
    const { origins = [] } = await chrome.permissions.getAll();
    if (ticket !== sequence) return;
    state = next;
    byId('setup').hidden = next.connected;
    byId('sitePrompt').hidden = next.phase !== 'pending' || origins.includes(next.origin + '/*');
    byId('approve').disabled = !!requesting;
    button.textContent = message(next.connected ? 'disconnect' : 'connect');
    button.classList.toggle('primary', !next.connected);
    byId('status').textContent = message(next.failed ? 'failure' : next.phase || (next.connected ? 'idle' : 'setup'));
    byId('task').hidden = !next.phase;
    byId('host').textContent = next.origin || '';
    byId('url').textContent = next.url || '';
    byId('approve').hidden = next.phase !== 'pending';
    byId('pause').hidden = !['ready', 'paused'].includes(next.phase);
    byId('pause').textContent = message(next.phase === 'paused' ? 'resume' : 'pause');
    if (grants === JSON.stringify(origins)) return;
    grants = JSON.stringify(origins);
    byId('grants').replaceChildren();
    for (const origin of origins) {
        const row = document.createElement('div');
        row.className = 'site';
        row.textContent = origin;
        const revoke = document.createElement('button');
        revoke.textContent = message('revoke');
        revoke.onclick = () => chrome.permissions.remove({ origins: [origin] }).then(() => refresh()).catch(showError);
        row.append(revoke);
        byId('grants').append(row);
    }
}

button.onclick = () => refresh(state.connected ? 'disconnect' : 'connect').catch(showError);
byId('stop').onclick = () => refresh('stop', state.approval).catch(showError);
byId('pause').onclick = () => refresh(state.phase === 'paused' ? 'resume' : 'pause', state.approval).catch(showError);
byId('approve').onclick = async () => {
    const { approval } = state;
    if (state.phase !== 'pending' || !approval || requesting) return;
    requesting = approval;
    byId('approve').disabled = true;
    byId('error').hidden = true;
    try {
        await refresh(byId('sitePrompt').hidden ? 'approve' : 'grant', approval);
    } catch {
        showError();
    } finally {
        requesting = undefined;
        byId('approve').disabled = false;
    }
};
refresh().catch(showError);
setInterval(() => refresh().catch(showError), 750);
