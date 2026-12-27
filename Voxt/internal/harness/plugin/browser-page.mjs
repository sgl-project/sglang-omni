// Runs in the isolated page world. Only preview a single identifiable
// composer. Never substitute the model's description for live field values.
export function compose(node) {
    const root = node.closest('[role=dialog]') || node.closest('form');
    if (
        !root ||
        root.querySelector(
            'input[type=password],input[type=file]:not([value=""])[value],[download],[data-attachment-id]',
        )
    )
        return;
    if ([...root.querySelectorAll('input[type=file]')].some((e) => e.files.length)) return;
    const draft = { to: '', cc: '', bcc: '', subject: '', body: '' };
    const seen = new Set();
    const fields = {
        to: 'to',
        recipients: 'to',
        收件人: 'to',
        cc: 'cc',
        抄送: 'cc',
        bcc: 'bcc',
        密送: 'bcc',
        密件抄送: 'bcc',
        subject: 'subject',
        subjectbox: 'subject',
        主题: 'subject',
        body: 'body',
        正文: 'body',
        'message body': 'body',
        邮件正文: 'body',
    };
    for (const e of root.querySelectorAll('input,textarea,[contenteditable=true]')) {
        const key = [e.name, e.getAttribute('aria-label'), e.labels?.[0]?.innerText, e.placeholder]
            .map((s) =>
                s
                    ?.trim()
                    .toLowerCase()
                    .replace(/[:：]$/, ''),
            )
            .find((s) => Object.hasOwn(fields, s));
        const value = e.isContentEditable ? e.innerText : e.value;
        if (e.type === 'file') continue;
        if (e.type === 'password' || /(password|one-time-code|cc-)/i.test(e.autocomplete || '')) return;
        if (!key) {
            if (value && (e.type === 'email' || e.type === 'hidden' || e.isContentEditable || e.type === 'textarea'))
                return;
            continue;
        }
        const field = fields[key];
        if (seen.has(field) || e.disabled || !e.getClientRects().length || e.type === 'hidden') return;
        seen.add(field);
        draft[field] = value;
    }
    // Recipient chips are not necessarily the contents of the address input.
    for (const chip of root.querySelectorAll('[data-hovercard-id],[email],[data-email],[data-recipient]')) {
        const address =
            chip.getAttribute('email') || chip.getAttribute('data-hovercard-id') || chip.getAttribute('data-email');
        const group = chip.closest(
            '[data-name=to],[data-name=cc],[data-name=bcc],[aria-label="To"],[aria-label="Cc"],[aria-label="Bcc"],[aria-label="收件人"],[aria-label="抄送"],[aria-label="密送"]',
        );
        const key = fields[(group?.getAttribute('data-name') || group?.getAttribute('aria-label') || '').toLowerCase()];
        if (!address || !key || !/^[^\s@,<>]+@[^\s@,<>]+$/.test(address) || !chip.getClientRects().length) return;
        draft[key] = [draft[key], address].filter(Boolean).join(', ');
    }
    if (!draft.to.trim() || !draft.body.trim() || /[\r\n]/.test(draft.to + draft.cc + draft.bcc + draft.subject))
        return;
    return JSON.stringify(draft);
}

export function mailLogin(url, current, fresh) {
    if (url.protocol !== 'https:' || url.port) return;
    const host = new URL(current).origin;
    // A fresh incognito profile cannot inherit the user's existing mailbox.
    if (fresh && host === url.origin && /^\/(?:mail\/?)?$/.test(url.pathname) && !url.search && !url.hash) {
        if (url.hostname === 'mail.google.com') return url.origin + '/';
        if (['outlook.live.com', 'outlook.office.com', 'outlook.office365.com'].includes(url.hostname))
            return url.origin + '/mail/';
    }
    if (
        url.hostname === 'mail.google.com' &&
        ['https://accounts.google.com', 'https://www.google.com', 'https://workspace.google.com'].includes(host)
    )
        return 'https://mail.google.com/';
    if (
        ['outlook.live.com', 'outlook.office.com', 'outlook.office365.com'].includes(url.hostname) &&
        ['https://login.live.com', 'https://login.microsoftonline.com', 'https://www.microsoft.com'].includes(host)
    )
        return url.origin + '/mail/';
}

export function loginURL(url) {
    return /^(accounts|login|signin|auth)\./i.test(url.hostname) ||
        /(?:^|[/?#&=])(?:log[-_]?in|sign[-_]?in|oauth2?|auth|sso)(?:[/?#&=]|$)/i.test(url.href);
}

// Probe only browser state and the presence of login fields before approval.
// Never return document text or controls from this call.
export async function verifyRead(request, url) {
    const { frameTree: { frame } } = await request('Page.getFrameTree');
    if (new URL(frame.url).origin !== url.origin || mailLogin(url, frame.url, true) || loginURL(url)) return false;
    const { executionContextId } = await request('Page.createIsolatedWorld', {
        frameId: frame.id, worldName: 'voxt-task',
    });
    const result = await request('Runtime.callFunctionOn', {
        executionContextId, returnByValue: true,
        functionDeclaration: function (expected) {
            return location.href === expected && location.origin === self.origin &&
                document.readyState !== 'loading' &&
                !document.querySelector('input[type=password],input[autocomplete=one-time-code],input[autocomplete=username]');
        }.toString(),
        arguments: [{ value: url.href }],
    });
    return !result.exceptionDetails && result.result?.value === true;
}
