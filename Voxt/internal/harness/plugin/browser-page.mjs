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
    // A form can submit controls located outside its DOM subtree.
    if (node.form && [...node.form.elements].some((e) => !root.contains(e))) return;
    const draft = { from: '', to: '', cc: '', bcc: '', subject: '', body: '' };
    const seen = new Set();
    const fields = {
        from: 'from',
        sender: 'from',
        发件人: 'from',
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
    for (const e of root.querySelectorAll('input,select,textarea,[contenteditable=true]')) {
        const keys = [e.name, e.getAttribute('aria-label'), e.labels?.[0]?.innerText, e.placeholder]
            .map((s) =>
                s
                    ?.trim()
                    .toLowerCase()
                    .replace(/[:：]$/, ''),
            )
            .filter((s) => Object.hasOwn(fields, s));
        const key = keys[0];
        if (keys.some((k) => fields[k] !== fields[key])) return;
        if (e.type === 'file') continue;
        if (e.type === 'password' || /(password|one-time-code|cc-)/i.test(e.autocomplete || '')) return;
        // A select's value contains only the first selected recipient.
        if (e.tagName === 'SELECT' && e.selectedOptions.length > 1) return;
        const value = e.isContentEditable ? e.innerText : e.value;
        if (!key) {
            if (value && (e.type === 'email' || e.type === 'hidden' || e.isContentEditable || e.type === 'textarea'))
                return;
            continue;
        }
        const field = fields[key];
        if (seen.has(field) || e.disabled || !e.getClientRects().length || e.type === 'hidden') return;
        if (field === 'from') {
            // Require one visible, unambiguous address in this composer. Do
            // not infer a sender from a login, page header or model argument.
            if (!globalThis.voxtControls.visible(e) || e.matches(':disabled') || e.multiple || e.form !== node.form) return;
            if (!e.checkVisibility({ opacityProperty: true, visibilityProperty: true })) return;
            if (e.tagName === 'SELECT' && e.selectedOptions[0]?.label.trim() !== value) return;
            if (e.tagName !== 'SELECT' && !['email', 'text'].includes(e.type)) return;
            const address = /^[a-zA-Z0-9_+%-]+(?:\.[a-zA-Z0-9_+%-]+)*@[a-zA-Z0-9](?:[a-zA-Z0-9-]*[a-zA-Z0-9])?(?:\.[a-zA-Z0-9](?:[a-zA-Z0-9-]*[a-zA-Z0-9])?)+$/;
            if (value.length > 254 || !address.test(value)) return;
        }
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
        if (!address || !['to', 'cc', 'bcc'].includes(key) || !/^[^\s@,<>]+@[^\s@,<>]+$/.test(address) || !chip.getClientRects().length) return;
        draft[key] = [draft[key], address].filter(Boolean).join(', ');
    }
    if (!draft.from || !draft.to.trim() || !draft.body.trim() || /[\r\n]/.test(draft.to + draft.cc + draft.bcc + draft.subject))
        return;
    return JSON.stringify(draft);
}

// What a control says when using it sends, buys, deletes or changes something.
// A second check: the model has judged the click already, in any language.
export const acts = /\b(?:send|submit|post|publish|share|reply|comment|buy|purchase|pay|donate|order now|place (?:your |an? )?order|check ?out|subscribe|unsubscribe|book|reserve|delete|remove|discard|erase|clear all|trash|archive|move to|mark (?:as|all)|flag|pin|star(?:red)?|snooze|mute|cancel (?:my |your |the |this )?\w+|confirm|accept|agree|approve|allow|authori[sz]e|grant|connect|install|download|upload|import|save|apply|update|create|add|join|follow|unfollow|like|vote|rate|report|block|invite|register|sign (?:in|up|out)|log ?(?:in|out|off)|merge|deploy|transfer|withdraw|start (?:a |your |my )?(?:free )?trial)\b|取消\S|发送|发布|发表|提交|回复|答复|评论|转发|分享|购买|支付|付款|下单|结算|订阅|退订|预订|预约|删除|移除|清空|清除|丢弃|归档|存档|移动到|移到|标记|星标|置顶|推迟|静音|报告|确认|确定|同意|接受|批准|授权|允许|安装|下载|上传|导入|保存|应用|更新|创建|新建|添加|加入|关注|点赞|投票|举报|拉黑|邀请|注册|登录|登入|登出|退出|注销|转账|提现|合并|部署/i;

// The same for an address, whose words are joined by any sign: a page can put
// "Continue" on a link that cancels an order.
export function actingAddress(url) {
    let path = url.pathname + url.search + url.hash;
    try {
        path = decodeURI(path);
    } catch {
        return true;
    }
    path = path.replace(/([a-z])([A-Z])/g, '$1 $2').replace(/[\s_\-./?=&+%#!]+/g, ' ');
    return /\b(?:cancel|destroy|logout|signout)/i.test(path) || acts.test(path.replace(/\b(?:log|sign) ?(?:in|on)\b/gi, ' '));
}

// What a sign-in leaves in an address. The model must not get it.
export const signInData = (url) =>
    [url.search, url.hash.replace(/^#[^?=&]*\?|^#/, '')].some((part) => [...new URLSearchParams(part).keys()].some((key) =>
        /^(?:code|ticket|session(?:_?id)?|[\w-]*token|samlresponse|assertion|otp)$/i.test(key)));

// Runs in the page. States what is seen of a control, and never whether using
// it is allowed: acts, submits and secret always ask, and so does whatever is
// not seen to be harmless. The model has said that the step changes nothing if
// harmless is true. Where the user is signed in that is not enough, as a mistake
// changes their account: sure means that the control shows by its kind, or by all
// that it says, that it only finds or shows something. This is against mistakes,
// not against a hostile site, which needs no click to change what it holds itself.
export function controlFacts(node, action, words, harmless, value) {
    const names = (e) => [e.name, e.id, e.title, e.placeholder, ...[...(e.labels ?? [])].map((l) => l.innerText), e.getAttribute('aria-label')].join('\n');
    const acting = (text) => new RegExp(words, 'i').test(text);
    // A choice can be saved at once, unless its form has a button for that and the markup runs nothing before.
    // A listener that a script added does not show here.
    const waits = () => {
        if (![...node.form?.elements ?? []].some((e) => ['submit', 'image'].includes(e.type))) return false;
        const up = [node.form];
        for (let e = node; e; e = e.parentElement) up.push(e);
        return !up.some((e) => ['onclick', 'onchange', 'oninput'].some((name) => e.getAttribute(name) !== null));
    };
    const plain = (texts, only) => {
        const said = texts.map((s) => s?.replace(/^[^\p{L}]+|[^\p{L}]+$/gu, '')).filter(Boolean);
        return said.length > 0 && said.every((s) => only.test(s));
    };
    const seen = { acts: false, submits: false, secret: false, harmless: false, sure: false };
    if (action === 'fill') {
        const list = node.tagName === 'SELECT', rich = node.isContentEditable;
        // Submitting it asks. A site could collect a number like these before that.
        seen.secret = /card.?(?:num|no\b)|\bcv[vc]\b|\biban\b|account.?num|routing|\bssn\b|social.?security|passport|passcode|\botp\b|one.?time|verification.?code|\b(?:pin|token|secret|api.?key)\b|卡号|账号|帳號|证件|身份证|护照|验证码|密码|密钥/i.test(names(node));
        // A list or a rich text can be saved at once, without a button.
        seen.acts = !!(list || rich) && (acting(names(node)) || (list && (acting(value) ||
            [...node.options].some((o) => o.text.replace(/\s+/g, ' ').trim().slice(0, 60) === value && acting(o.label + '\n' + o.value)))));
        seen.harmless = !(list || rich) || harmless;
        // The whole label of a list, as "Who can view this" is a setting.
        seen.sure = !list || waits() || plain([...[...node.labels ?? []].map((l) => l.innerText), node.getAttribute('aria-label'), node.title],
            /^(?:(?:sort|filter|order)(?: by\b.*)?|sort order|show|view|(?:(?:items|results|rows) )?per page|排序(?:方式)?|筛选|显示|每页(?:显示|条数)?)$/i);
        return seen;
    }
    const says = [node.innerText, node.value, node.title, names(node)].join('\n');
    // A long text on a row, such as a message in a list, is what the row shows,
    // not what a click does. A short one can be a command.
    const role = node.getAttribute('role');
    const row = node.matches('tr,[role=row],[role=option],[role=treeitem]');
    const command = row ? [node.innerText, node.value, node.title, ...names(node).split('\n')].filter((s) => s && String(s).trim().length <= 80).join('\n') : says;
    const submits = ['submit', 'image'].includes(node.type);
    seen.acts = acting(command);
    seen.harmless = harmless && role !== 'switch';
    const shows = () => {
        // An entry of a list has more to say than a choice such as "Done".
        if (row) return role !== 'option' || (node.innerText || '').trim().length > 40;
        // Any other link is opened, not clicked. A bare "#" says nothing.
        if (node.matches('a[href]') && node.protocol !== 'javascript:' && /[^#!/]/.test(node.hash)) {
            let to;
            try {
                to = decodeURIComponent(node.hash);
            } catch {
                return false;
            }
            return !/cancel|destroy|log-?out|sign-?out/i.test(to) && !acting(to.replace(/([a-z])([A-Z])/g, '$1 $2').replace(/[^\p{L}\d]+/gu, ' '));
        }
        if (role === 'tab' || node.matches('summary') || node.getAttribute('aria-expanded') !== null || ![null, 'false'].includes(node.getAttribute('aria-haspopup'))) return true;
        return plain([node.innerText, node.tagName === 'INPUT' ? node.value : '', node.getAttribute('aria-label'), node.title],
            /^(?:search|搜索|(?:next|previous|prev|older|newer)(?: (?:page|results|messages))?|(?:load|show|see|view|read) (?:more|less)(?: (?:results|messages))?|(?:expand|collapse)(?: all)?|(?:下|上)一?页|(?:加载|显示|查看)更多|展开(?:全部)?|收起)$/i);
    };
    // Ticking or picking something in a form does not send it.
    const ticks = ['checkbox', 'radio'].includes(node.type) || (!submits && ['checkbox', 'radio'].includes(role));
    const picks = ticks || (!submits && ['tab', 'option', 'treeitem'].includes(role));
    seen.sure = ticks ? waits() : !submits && shows();
    const form = node.form ?? node.closest('[role=dialog]') ?? node.closest('form');
    if (!form || picks) return seen;
    // A button in a form sends it, unless the form is seen to be a search.
    const finds = /\bsearch|\bquery\b|\bq\b|\bfind\b|\bfilter|keyword|搜索|搜寻|查找|查询|筛选|关键[字词]/i;
    const texts = [...form.querySelectorAll('input:not([type]),input[type=text],input[type=search]')];
    // A field named "action" hides the form's own.
    const search = form.method === 'get' && typeof form.action === 'string' && new URL(form.action, location.href).origin === location.origin &&
        !acting(form.action.replace(/[\W_]+/g, ' ')) && !/\bcancel/i.test(form.action) && !node.hasAttribute('formaction') && !node.hasAttribute('formmethod') &&
        !form.querySelector('textarea,[contenteditable=true],input[type=email],input[type=tel],input[type=password],input[type=file]') &&
        (form.getAttribute('role') === 'search' || finds.test(says) || (texts.length === 1 && (texts[0].type === 'search' || finds.test(names(texts[0])))));
    seen.sure ||= search && submits; // any other button there runs a script of its own
    seen.submits = !search && (submits || texts.length > 0 || !!form.querySelector('textarea,[contenteditable=true],input[type=email],input[type=tel]'));
    return seen;
}

export function loginURL(url) {
    return /^(accounts|login|signin|auth)\./i.test(url.hostname) ||
        /(?:^|[/?#&=])(?:log[-_]?in|sign[-_]?in|oauth2?|auth|sso)(?:[/?#&=]|$)/i.test(url.href);
}

// Probe only browser state and the presence of login fields before approval.
// Never return document text or controls from this call.
export async function verifyRead(request, url) {
    const { frameTree: { frame } } = await request('Page.getFrameTree');
    if (new URL(frame.url).origin !== url.origin || loginURL(url)) return false;
    const { executionContextId } = await request('Page.createIsolatedWorld', {
        frameId: frame.id, worldName: 'voxt-task',
    });
    const result = await request('Runtime.callFunctionOn', {
        executionContextId, returnByValue: true,
        functionDeclaration: function (expected) {
            return location.href === expected && location.origin === self.origin &&
                document.readyState !== 'loading' &&
                !document.querySelector('input[type=password],input[autocomplete=one-time-code],input[autocomplete~=username]');
        }.toString(),
        arguments: [{ value: url.href }],
    });
    return !result.exceptionDetails && result.result?.value === true;
}
