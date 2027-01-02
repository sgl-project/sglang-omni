// What addresses and names say. The code that runs in a page is in browser-world.js.

// What a control says when using it sends, buys, deletes or changes something.
// A second check: the model has judged the click already, in any language.
export const acts = /\b(?:send|submit|post|publish|share|reply|comment|buy|purchase|pay|donate|order now|place (?:your |an? )?order|check ?out|subscribe|unsubscribe|book|reserve|delete|remove|discard|erase|clear all|trash|archive|move to|mark (?:as|all)|flag|pin|star(?:red)?|snooze|mute|cancel (?:my |your |the |this )?\w+|confirm|accept|agree|approve|allow|authori[sz]e|grant|connect|install|download|upload|import|save|apply|update|create|add|join|follow|unfollow|like|vote|rate|report|block|invite|register|sign (?:in|up|out)|log ?(?:in|out|off)|merge|deploy|transfer|withdraw|start (?:a |your |my )?(?:free )?trial)\b|取消\S|发送|发布|发表|提交|回复|答复|评论|转发|分享|购买|支付|付款|下单|结算|订阅|退订|预订|预约|删除|移除|清空|清除|丢弃|归档|存档|移动到|移到|标记|星标|置顶|推迟|静音|报告|确认|确定|同意|接受|批准|授权|允许|安装|下载|上传|导入|保存|应用|更新|创建|新建|添加|加入|关注|点赞|投票|举报|拉黑|邀请|注册|登录|登入|登出|退出|注销|转账|提现|合并|部署/i;

// The same for what a link says. In a long one, mostly the title of what it opens, a few words are seldom a command,
// such as "Resample audio at the live rate", unless it starts with one.
const startsActing = new RegExp('^\\W*(?:' + acts.source + ')', 'i'), inTitles = /\b(?:rate|like|report|comment|update|add|create|import|connect|block|flag|pin)\b/gi;
export const actingLabel = (...said) => said.some((text) => text && acts.test(text.trim().length > 40 && !startsActing.test(text) ? text.replace(inTitles, ' ') : text));

// The same for an address, whose words are joined by any sign: a page can put
// "Continue" on a link that cancels an order.
export function actingAddress(url) {
    // As a folder these name what a page shows, as in /post/123.
    let path = url.pathname.replace(/\/(?:post|comment|book|report)(?=\/|$)/gi, '/') + url.search + url.hash;
    try {
        path = decodeURI(path);
    } catch {
        return true;
    }
    path = path.replace(/([a-z])([A-Z])/g, '$1 $2').replace(/[\s_\-./?=&+%#!]+/g, ' ');
    return /\b(?:cancel|destroy|logout|signout)/i.test(path) || acts.test(path.replace(/\b(?:log|sign) ?(?:in|on)\b/gi, ' '));
}

// Whether an address differs from that of its page only by a search, a part of a list or a place on it. None holds
// another address: a page that leads on to it could carry what was read to another site.
export function showingAddress(url) {
    let said;
    try {
        said = decodeURIComponent(url.search + url.hash);
    } catch {
        return false;
    }
    // What a search asks to be so, as is:starred, does nothing.
    return !/\/\/|\\|%2f/i.test(said) && !acts.test(said.replace(/\bis:\w+/gi, '').replace(/[\W_]+/g, ' ')) && !actingAddress(url) && !signInData(url) && !loginURL(url) &&
        [...url.searchParams.keys()].every((key) => /^(?:q|query|search|keywords?|page|p|sort|order|filter|tab|lang|hl)$/i.test(key));
}

// What a sign-in leaves in an address. The model must not get it.
const addressHasKey = (url, key) =>
    [url.search, url.hash.replace(/^#[^?=&]*\?|^#/, '')].some((part) => [...new URLSearchParams(part).keys()].some(name =>
        key.test(name)));
const hasSignInKeys = (url) => addressHasKey(url,
    /^(?:code|ticket|session(?:_?id)?|[\w-]*token|samlresponse|assertion|otp)$/i);
export const signInData = hasSignInKeys;

// In an isolated page those same keys can be ordinary pagination or business data.
// Credential keys are different and never need a callback-shaped path. A login,
// callback or root authorization return makes the ambiguous keys sign-in data too.
const signInReturn = /(?:^|\/)(?:[\w-]*callback[\w-]*|signin-oidc)(?:\/|$)/i;
export const signInReturnData = (url) =>
    addressHasKey(url, /^(?:access_token|id_token|refresh_token|samlresponse|assertion|otp)$/i) ||
    ((loginURL(url) || url.pathname === '/' || signInReturn.test(url.pathname)) && hasSignInKeys(url));

export function loginURL(url) {
    return /^(accounts|login|signin|auth)\./i.test(url.hostname) ||
        /(?:^|[/?#&=])(?:log[-_]?in|sign[-_]?in|oauth2?|auth|sso)(?:[/?#&=]|$)/i.test(url.href);
}
