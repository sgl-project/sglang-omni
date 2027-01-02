"""The JavaScript that reads and marks the page."""

from __future__ import annotations

from gateway.executor.targets import BOXES, KINDS

# Note (Jiaxin Deng): static on purpose; an animated mark changes the frame during settle, so frame prefill would miss.
MARK_JS = """([x,y])=>{document.getElementById('__sglive_mark')?.remove();if(x===null)return;
const m=document.createElement('div');m.id='__sglive_mark';
m.style.cssText=`position:fixed;left:${x-14}px;top:${y-14}px;width:28px;height:28px;border:3px solid #ff3b30;
border-radius:50%;box-sizing:border-box;pointer-events:none;z-index:2147483647`;document.documentElement.appendChild(m)}"""
CONTROLS = "a,button,input,select,textarea,label,[role=button]"
CLICKABLE_PARENTS = (
    "a,button,[role=button],[role=tab],[role=checkbox],[role=radio],"
    "[role=switch],[role=menuitem],[role=option],[onclick],[tabindex]"
)
MARK_CLICKABLE_LABELS_JS = (
    "(()=>{const roots=[document];for(const r of roots)for(const e of r.querySelectorAll('*'))"
    "if(e.shadowRoot)roots.push(e.shadowRoot);"
    "const hasEv=n=>typeof getEventListeners==='function'&&"
    "['click','mousedown','mouseup','pointerdown','pointerup'].some(k=>getEventListeners(n)[k]?.length);"
    "const hasReact=n=>Object.keys(n).some(k=>k.startsWith('__reactProps$')&&(n[k]?.onClick||n[k]?.onMouseDown||n[k]?.onPointerDown));"
    "const isReactRoot=n=>Object.keys(n).some(k=>k.startsWith('_reactListening'));"
    "const set=new WeakSet();for(const r of roots)for(const l of r.querySelectorAll('label')){"
    "let ok=hasEv(l)||hasReact(l);"
    "for(let n=l.assignedSlot||l.parentElement||l.getRootNode().host;"
    "!ok&&n&&n!==document.body&&n!==document.documentElement;"
    "n=n.assignedSlot||n.parentElement||n.getRootNode().host)"
    "if(hasReact(n)||(hasEv(n)&&!isReactRoot(n)))ok=true;"
    "if(ok)set.add(l)}window.sgliveClickableLabels=set})()"
)
# A checkbox or radio without a label of its own is named by the row it stands in.
ROW = "(c.closest('li,tr,[role=row],[role=listitem]')||c.parentElement||c)"
ROW_TEXT = (
    f"(c.matches('{BOXES}')&&!(c.labels&&c.labels.length)&&!c.getAttribute('aria-label')?"
    f"({ROW}.innerText||''):'')"
)
# Note (if212): Ant Design draws a button of two Chinese characters with a space between them, 登 录 for 登录 (Log in).
ONE_WORD = ".replace(/^\\s*([\\u4e00-\\u9fff])\\s+([\\u4e00-\\u9fff])\\s*$/,'$1$2')"
CONTROL_TEXT = (
    "[renderedText(c),c.value,c.placeholder,c.getAttribute('aria-label'),c.name,c.id,c.title,"
    f"c.labels?[...c.labels].map(renderedText).join(' '):'',{ROW_TEXT}].filter(Boolean)"
    # A label element keeps the space, or a click in the field of 密 码 (Password) would move onto the label.
    f".map(t=>c.matches('label')?t:String(t){ONE_WORD}).join(' ')"
)
ANCESTOR_JS = (
    "const up=(e,s)=>{for(;e;e=e.assignedSlot||e.parentElement||e.getRootNode().host)"
    "if(e.matches&&e.matches(s))return e;return null};"
)
# What each control was on the screenshot: its place, its text with its row's, and whether a click reached its middle.
# Open shadow roots and frames of the same origin are searched too; a frame counts from its own corner.
CONTROL_JS = (
    "const ROWS='li,tr,[role=row],[role=listitem]',row=new Map(),lists=new Map();"
    # The label of a button component is in the page and only shown in its slot.
    "const said=e=>e.textContent+[...e.querySelectorAll('slot')].flatMap(s=>s.assignedNodes({flatten:true}))"
    ".map(n=>n.textContent).join('');const own=e=>e.tagName+said(e);"
    "const slotText=e=>[...e.querySelectorAll('slot')].flatMap(s=>s.assignedNodes().length?s.assignedNodes({flatten:true}):[])"
    ".map(n=>n.innerText??n.textContent).join('');const renderedText=e=>(e.innerText||'')+slotText(e);"
    f"{ANCESTOR_JS}"
    "const holds=(e,h)=>{for(let n=h;n;n=n.assignedSlot||n.parentElement)if(e===n)return true;return false};"
    # The row of a button in a shadow root can be outside it.
    "const rowOf=e=>{for(;e;e=e.getRootNode().host){const r=e.closest(ROWS);if(r)return r}return null};"
    # Outside a marked row, the parent stands for the row, unless it is the page itself or holds controls of one name,
    # as a list of rows does: text that changes anywhere in those says nothing about this control.
    f"const list=p=>{{if(!lists.has(p)){{const names=[...p.querySelectorAll('{CONTROLS}')].map(own);"
    "lists.set(p,p===p.ownerDocument.body||new Set(names).size<names.length)}return lists.get(p)};"
    "const around=e=>rowOf(e)||(e.parentElement&&!list(e.parentElement)?e.parentElement:null);"
    "const text=e=>{const r=around(e);if(r&&!row.has(r))row.set(r,said(r));return own(e)+'|'+(r?row.get(r):'')};"
    # A frame can be drawn larger or smaller than the page in it, and CSS padding shifts its inner viewport.
    "const corner=f=>{const r=f.getBoundingClientRect(),s=getComputedStyle(f),sx=r.width/f.offsetWidth||1,sy=r.height/f.offsetHeight||1;"
    "return [r.x+(f.clientLeft+(parseFloat(s.paddingLeft)||0))*sx,r.y+(f.clientTop+(parseFloat(s.paddingTop)||0))*sy,sx,sy]};"
    "const whole=(e,r=e.getBoundingClientRect())=>{for(let w=e.ownerDocument.defaultView;w&&w!==window;w=w.parent){"
    "const [x,y,sx,sy]=corner(w.frameElement);r=new DOMRect(r.x*sx+x,r.y*sy+y,r.width*sx,r.height*sy)}return r};"
    "const cut=(a,b)=>{const x=Math.max(a.left,b.left),y=Math.max(a.top,b.top);return new DOMRect(x,y,"
    "Math.max(0,Math.min(a.right,b.right)-x),Math.max(0,Math.min(a.bottom,b.bottom)-y))};"
    # Where the content of an element can be seen: in a frame or a scrolled list, only what that has not cut off.
    "const shown=new Map(),inside=e=>{if(!shown.has(e)){let box=within(e);const s=getComputedStyle(e),{overflow,display}=s;"
    "if(e.contentDocument){const [x,y,sx,sy]=corner(e);"
    "const w=Math.max(0,e.clientWidth-(parseFloat(s.paddingLeft)||0)-(parseFloat(s.paddingRight)||0));"
    "const h=Math.max(0,e.clientHeight-(parseFloat(s.paddingTop)||0)-(parseFloat(s.paddingBottom)||0));"
    "box=cut(box,whole(e,new DOMRect(x,y,w*sx,h*sy)))}"
    "else if(!overflow.includes('visible')&&!/^(inline|contents)$/.test(display)&&!e.matches('html,body'))"
    "box=cut(box,whole(e));shown.set(e,box)}return shown.get(e)};"
    # What is placed on its own is not cut off by the elements it is not placed in.
    "const within=e=>{const d=e.ownerDocument,{position}=getComputedStyle(e);let p=e;"
    "do p=p.assignedSlot||p.parentElement||p.getRootNode().host||d.defaultView?.frameElement;"
    "while(p?.ownerDocument===d&&(position==='fixed'||position==='absolute'&&getComputedStyle(p).position==='static'));"
    "return p?inside(p):new DOMRect(-1e6,-1e6,2e6,2e6)};"
    "const rect=e=>cut(whole(e),within(e));"
    # What lies under a point: the element of the page, then the one inside it if that is a frame or a shadow root.
    "const under=(x,y)=>{const path=[];for(let root=document;root;){const e=root.elementFromPoint(x,y);"
    "if(!e||e===path.at(-1))break;path.push(e);if(e.contentDocument){const [left,top,sx,sy]=corner(e);x=(x-left)/sx;y=(y-top)/sy}"
    "root=e.shadowRoot||e.contentDocument}return path};"
    "const open=(e,r,p)=>under(...(p||[r.x+r.width/2,r.y+r.height/2])).some(h=>holds(e,h));"
    "const roots=()=>{const found=[document];for(const root of found)for(const e of root.querySelectorAll('*')){"
    "const inner=e.shadowRoot||e.contentDocument;if(inner)found.push(inner)}return found};"
    # A video or a canvas is a control too: it is known by its place, as its picture changes all the time.
    # It is one only where the click lands on it, not on something drawn over it.
    f"const all=()=>roots().flatMap(root=>[...root.querySelectorAll('{CONTROLS},[contenteditable],video,canvas')]);"
    # An element that holds others is known by its row alone: its text is all of theirs. A dialog that was hidden and
    # has opened is not what was there.
    "const mark=e=>{const r=rowOf(e);if(r&&!row.has(r))row.set(r,said(r));"
    "return [e.childElementCount?'':own(e)+(e.currentSrc||e.src||''),r?row.get(r):'',"
    "e.checkVisibility({opacityProperty:true,visibilityProperty:true}),e.childElementCount?'':e.textContent]};"
)
# Note (if212): these read the label of a control for a name with a Chinese role word.
LABEL_JS = (
    f"const any=kind+',{CONTROLS}',wholeLabel=new RegExp(pattern,'i'),"
    # The text of a control inside a label element or a card names only that control, such as the link in 我已阅读并同意《用户协议》 (I agree to the Terms), and an option names its dropdown only while it shows.
    "ownLabel=c=>[...c.querySelectorAll(kind+',option:not(:checked)')]"
    ".reduceRight((t,n)=>t.replace(renderedText(n),' '),renderedText(c)||c.value||c.placeholder||''),"
    # A box shows a tick, a switch on or off and a dropdown its value, so only a label element shows which one it is.
    f"shownLabel=c=>[c.matches('{BOXES},{KINDS['dropdown']},[role=switch]')?'':ownLabel(c),...[...c.labels||[]].map(ownLabel)].join(' '),"
    # The text of a row names its box only if it has no other one.
    f"rowLabel=c=>c.matches('{BOXES}')&&{ROW}.querySelectorAll('{BOXES}').length<2?{ROW_TEXT}:'',"
    "labelText=c=>[ownLabel(c),shownLabel(c),rowLabel(c),c.title,c.getAttribute('aria-label'),...[...c.querySelectorAll('img')].map(i=>i.alt)].join(' '),"
    # A count is no label, such as 120 or 1.2万条 (12,000 comments).
    "uncounted=t=>t.replace(/\\d+([a-z]+| ?[万亿]?[\\u4e00-\\u9fff]?(?![\\u4e00-\\u9fff]))/gi,' ');"
)
# Note (if212): a wrong move opens a link and a miss costs a retry, so the click stays on anything that has the label, and on a control that shows no other one.
STAY_JS = (
    "const near=up(e,any),"
    # Any element can be drawn as a button, so the text at the click counts too.
    f"here=near||!e.querySelector('{CONTROLS}')?labelText(near||e):[...e.childNodes].map(n=>n.nodeType===3?n.data:'').join(' '),"
    "saidHere=near?shownLabel(near):renderedText(e);"
    # An answer is read whole, as 不同意 (Disagree) is not 同意 (Agree), but 立即登录 (Log in now) is 登录 (Log in).
    "if((/checkbox|radio/.test(kind)?wholeLabel:new RegExp(label,'i')).test(here)"
    # A Latin text is no other label for a Chinese one, as an icon font writes a bin as delete.
    "||!(/[\\u4e00-\\u9fff]/.test(label)?/[\\u4e00-\\u9fff]/:/[\\p{L}\\d]/u).test(/\\d/.test(label)?saidHere:uncounted(saidHere)))return null;"
)
DESCRIBE_JS = (
    f"([x,y,kind])=>{{{CONTROL_JS}"
    "const e=under(x,y).at(-1);if(!e||e.matches('iframe,frame'))return null;"
    "const local=[e.ownerDocument];for(const root of local)for(const node of root.querySelectorAll('*'))"
    "if(node.shadowRoot)local.push(node.shadowRoot);"
    "const unlinked=local.some(root=>[...root.querySelectorAll('label')].some(l=>!l.control));"
    f"const c=up(e,'{CONTROLS}')||e;"
    f"return {{tag:c.tagName.toLowerCase(),control:c!==e||e.matches('{CONTROLS}'),kind:!kind||!!up(e,kind),"
    f"unlinked_label:unlinked,text:{CONTROL_TEXT}.slice(0,300)}}}}"
)
SNAP_JS = (
    f"([x,y,words,radius,kind,label,pattern])=>{{{CONTROL_JS}{LABEL_JS}"
    "const e=under(x,y).at(-1);if(!e||e.matches('iframe,frame'))return null;"
    f"if(label){{{STAY_JS}}}"
    "const local=[e.ownerDocument];for(const root of local)for(const node of root.querySelectorAll('*'))"
    "if(node.shadowRoot)local.push(node.shadowRoot);"
    f"let best=null,bs=1e9;for(const root of local)for(const c of root.querySelectorAll(kind||'{CONTROLS}')){{"
    "if(c.matches('label')&&!c.control&&!c.ownerDocument.defaultView?.sgliveClickableLabels?.has(c)&&"
    f"!up(c,'{CLICKABLE_PARENTS}'))continue;"
    "const r=rect(c);if(!r.width||!r.height)continue;"
    f"const t={CONTROL_TEXT}.toLowerCase();const k=t.match(/[a-z0-9]+/g)||[];"
    "if(label?!wholeLabel.test(labelText(c)):!words.every(w=>/^[a-z0-9]+$/.test(w)?k.includes(w):t.includes(w)))continue;"
    "const d=Math.hypot(Math.max(r.left-x,0,x-r.right),Math.max(r.top-y,0,y-r.bottom));"
    "if(d>radius)continue;"
    "const hits=under(r.x+r.width/2,r.y+r.height/2);"
    "if(!hits.length||!(label?up(hits.at(-1),any)===c:hits.some(h=>holds(c,h))))continue;"
    # A control with no words beyond the name ("Save", not "Save as template") wins over a nearer one.
    "const more=label?/\\p{L}/u.test(uncounted((shownLabel(c)+rowLabel(c)).replace(wholeLabel,' '))):!k.filter(w=>w.length>2).every(w=>words.includes(w));"
    "const sc=d+(more?radius:0);"
    "if(sc<bs){bs=sc;best=[r.x+r.width/2,r.y+r.height/2];}}return best}"
)
# Only controls with a name and kind participate in dispatch context comparisons.
ACTIONABLE_JS = (
    "const actionKey=(e,ownName)=>{const actionable=e.matches('a,button,input,select,textarea,[role=button]')||"
    "e.isContentEditable||(e.matches('label')&&!!e.control);if(!actionable)return null;"
    "const root=e.getRootNode(),labelled=(e.getAttribute('aria-labelledby')||'').split(/\\s+/)"
    ".filter(Boolean).map(id=>root.getElementById?.(id)?.textContent||'').join(' ').trim();"
    "const labels=[...(e.labels||[])].map(l=>l.textContent).join(' ').trim();"
    "const text=e.matches('input[type=button],input[type=submit],input[type=reset]')?e.value:"
    "e.matches('input,select,textarea')||e.isContentEditable?'':(ownName||own(e)).slice(e.tagName.length);"
    "const name=(labelled||e.getAttribute('aria-label')||labels||text||e.title||e.placeholder||e.name||'')"
    ".replace(/\\s+/g,' ').trim();"
    "return [e.tagName,e.getAttribute('role')||'',e.matches('input,button,select')?e.type:'',name]};"
    "const enabled=e=>{if(e.matches(':disabled'))return false;"
    "for(let n=e;n;n=n.assignedSlot||n.parentElement||n.getRootNode().host)"
    "if(n.matches('[aria-disabled=\"true\" i],[inert]'))return false;return true};"
)
# What names a place with no control, such as a seat in a drawn plan: the nearest words to its left and above it, and the
# nearest that the page shows only once, because rows can end in the same count and every card can say Delete.
# The one closest to the point counts as well: in a dense grid, a name in the next row can be more level with it.
WORDS_JS = (
    # Each text in view, with its place and whether anything covers it.
    "const words=()=>roots().flatMap(root=>{const d=root.ownerDocument||root,found=[];if(!d.defaultView)return found;"
    "const w=d.createTreeWalker(root,NodeFilter.SHOW_TEXT),g=d.createRange();"
    "while(w.nextNode()){const t=w.currentNode.data.trim();if(!t)continue;g.selectNodeContents(w.currentNode);"
    "const p=w.currentNode.parentElement||root.host,q=cut(whole(p,g.getBoundingClientRect()),inside(p));"
    "if(!q.width||!q.height||q.bottom<=0||q.top>=innerHeight)continue;"
    "found.push([t,q,under(q.x+q.width/2,q.y+q.height/2).some(h=>p.contains(h)||h.contains(p))])}return found});"
    "const beside=(found,x,y)=>{const count=new Map();for(const [t] of found)count.set(t,(count.get(t)||0)+1);"
    "const near=(gap,ahead)=>{const side=found.filter(([,r])=>gap(r)<20&&ahead(r)>=0)"
    ".sort(([,a],[,b])=>gap(a)-gap(b)||ahead(a)-ahead(b));"
    "const plain=side.filter(([t])=>/\\p{L}/u.test(t)),once=plain.filter(([t])=>count.get(t)<2);"
    "return [side[0],once[0]||plain[0],once.sort(([,a],[,b])=>gap(a)+ahead(a)-gap(b)-ahead(b))[0]]};"
    "return [...near(r=>Math.max(r.top-y,y-r.bottom,0),r=>x-r.right),"
    "...near(r=>Math.max(r.left-x,x-r.right,0),r=>y-r.bottom)]};"
    # Once eased, a number that went up in its place is a count, not another row or column.
    "const renamed=(was,now,x,y,eased)=>{const has=(found,t)=>found.some(([u])=>u===t),next=beside(now,x,y);"
    "const bare=t=>(t||'').replace(/\\d+/g,'0');"
    "return beside(was,x,y).some((w,i)=>{const t=w?.[0],n=next[i]?.[0];if(t===n)return !!w&&w[2]&&!next[i][2];"
    "return !(eased&&bare(t)===bare(n)&&!has(now,t)&&!has(was,n))})};"
)
# seen: every element that was drawn, with its place and its text with its row's. What lies over a control, or is none
# that is listed, is known by these.
LAYOUT_JS = (
    f"()=>{{{CONTROL_JS}{WORDS_JS}{ACTIONABLE_JS}const layout=all().map(c=>{{const r=rect(c),opened=open(c,r),name=own(c);"
    "const key=opened&&r.width&&r.height?actionKey(c,name):null;"
    "return [c,r,text(c),opened,name,key?enabled(c):false,key]});"
    "layout.seen=new Map(roots().flatMap(root=>[...root.querySelectorAll(root.body?'body,body *':'*')])"
    ".filter(e=>e.getClientRects().length).map(e=>[e,[whole(e),mark(e)]]));"
    "layout.words=words();return layout}"
)
BATCH_CLICK_JS = r"""
    let mismatch = false;
    const conflicts = (cover, land, original, opened, key) => {
        const [expected, observed, previousPoint] = batchClick;
        const normalize = value => value.normalize('NFKC').trim().replace(/\s+/g, ' ').toLowerCase();
        const wanted = normalize(expected);
        if (!wanted || !cover) return false;

        // Note (EddieTzy): A panel can disappear and expose an unrelated button under the old one.
        const hit = up(cover, 'button,a[href],input,select,textarea,[role=button]');
        if (hit && original && opened && key?.[3] && wanted === normalize(key[3])
                && hit !== original && enabled(hit)) {
            const label = actionKey(hit)?.[3];
            return !!label && bare(normalize(label)) !== bare(wanted) &&
                layout.some(([element, bounds,, wasOpen, name]) =>
                    element !== original && !wasOpen && on(bounds, ...land) &&
                    (element === hit || (name === own(hit) && element.tagName === hit.tagName)));
        }

        // Note (EddieTzy): A later click can guess a menu position before the first click opens it.
        if (!previousPoint || !observed || hit || cover.isContentEditable ||
                up(cover, interactive) || cover.onclick || getComputedStyle(cover).cursor === 'pointer' ||
                !cover.innerText?.trim() || normalize(cover.innerText).includes(wanted) ||
                normalize(observed).includes(wanted)) return false;
        const opener = under(...previousPoint).at(-1);
        if (!opener) return false;
        const scope = up(opener, 'li,tr,[role=listitem],[role=row],[role=group],[role=toolbar]');
        const trigger = up(opener, '[aria-controls],[popovertarget]');
        if (!scope && !trigger) return false;
        if (layout.some(entry => entry[3] && entry[6] && normalize(entry[6][3]) === wanted)) return false;

        let match;
        for (const element of controls()) {
            if (element.ownerDocument !== document ||
                    !element.matches('button,a[href],[role=button],input[type=submit],input[type=button]') ||
                    !enabled(element) || normalize(actionKey(element)[3]) !== wanted) continue;
            const bounds = rect(element);
            if (!bounds.width || !bounds.height || !open(element, bounds)) continue;
            if (match || on(bounds, ...land)) return false;
            match = element;
        }
        if (!match) return false;
        const ids = trigger?.getAttribute('aria-controls') || trigger?.getAttribute('popovertarget') || '';
        return scope?.contains(match) || ids.split(/\s+/).some(id => id && document.getElementById(id)?.contains(match));
    };
"""
# Whether the control under each point is still there and can be clicked where the click lands: false if not, null if
# there is no control to tell by. A point is where the model aimed and where the snap put it. A control drawn anew, or a
# row reused for other text, is where its text appeared since. If it is gone for good, a click may land only where no
# other control of the screenshot has taken its place. A control that stayed while its own text or its row's changed
# is another row of a list updated in place. Once eased, right after a skip or after the reply's own actions, a change
# of digits alone is a clock or a count. A parent that only stands for a row is taken less strictly: digits may always
# change in it, and once eased any of its text. On the look after a skip, a row whose text only grew in one place is a
# reply that is still being written.
# A control a click could reach goes before one that only lies there, such as a row its list has cut off.
# What is drawn over a control, such as an icon over the end of a field, or where there is no control, is in place if the
# click lands on the element that was there, with the same text but for digits.
IN_PLACE_JS = (
    f"([layout,points,eased,again,checkContext,repeatWords,batchClick])=>{{{CONTROL_JS}{WORDS_JS}{ACTIONABLE_JS}"
    "const on=(r,x,y)=>x>=r.left&&x<r.right&&y>=r.top&&y<r.bottom;"
    "const bare=t=>t.replace(/\\d+/g,'0');"
    # Whether the text of a row, more than the control's own, only grew in one place after its start.
    "const grown=(was,now,name)=>{const [a,b,own]=[was,now,name].map(t=>bare(t).replace(/\\s/g,''));let i=0;"
    "while(i<a.length&&a[i]===b[i])i++;return again&&i>0&&a!==own&&b.slice(i).endsWith(a.slice(i))};"
    f"const interactive='{CLICKABLE_PARENTS},label,summary,canvas,video,iframe,[contenteditable],[role=link]';"
    f"{BATCH_CLICK_JS}"
    "let current;const controls=()=>current??=all();const target=()=>{"
    "const found=points.map(([aim,land])=>{const path=under(...land),cover=path.at(-1);"
    "const still=e=>{const before=layout.seen.get(e);if(!before||!on(before[0],...land))return false;"
    "const [name,old,visible,label]=before[1],[next,now,seen]=mark(e);"
    "return bare(next)===bare(name)&&seen===visible&&(bare(now)===bare(old)||grown(old,now,label))};"
    "const [c,r,old,opened,name,,key]=layout.filter(([e,r])=>on(r,...aim)&&"
    "(!e.matches('video,canvas')||e===cover))"
    ".sort(([,a,,p],[,b,,q])=>q-p||a.width*a.height-b.width*b.height)[0]||[];"
    # Where there is no control, a frame or a shadow root is known by its place, as a video is. On the look after a skip,
    # what stayed there is in place whatever is beside it: that can be a text that is still being written.
    "if(batchClick&&path.length===1)mismatch=conflicts(cover,land,c,opened,key);"
    "if(!c){const stayed=still(path[0]);"
    "return !(again&&stayed)&&renamed(layout.words,words(),...aim,eased)?false:stayed||null}"
    "const live=e=>e.isConnected&&!!e.ownerDocument.defaultView;const was=new Map(layout.map(([e,,t])=>[e,t]));"
    # Note (XXXXRT666): a second click in the reply compares pixels captured after the first one replaced the button.
    "if(repeatWords?.length&&key?.[3]&&!live(c)&&on(r,...land)){"
    f"const buttons='{KINDS['button']}',hit=up(cover,buttons);"
    "if(c.matches(buttons)&&hit){const next=actionKey(hit)[3],label=(next+' '+renderedText(hit)).toLowerCase();"
    "if(/\\p{L}/u.test(label)&&bare(next)!==bare(key[3])&&repeatWords.some(w=>!label.includes(w)))return false}}"
    "const drawn=new Map(controls().filter(e=>!was.has(e)).map(e=>[text(e),e]));"
    "const same=live(c)&&text(c)===old?[c]:controls().filter(e=>was.get(e)!==old&&text(e)===old);"
    "const digits=()=>bare(text(c))===bare(old),named=()=>own(c)===name||(eased&&bare(own(c))===bare(name));"
    "const longer=()=>grown(old.slice(name.length+1),text(c).slice(own(c).length+1),name.slice(c.tagName.length));"
    "const kept=()=>named()&&(rowOf(c)?eased&&(digits()||longer()):eased||digits());"
    "const now=same.length||!live(c)||!kept()?same:[c];"
    "if(!now.length)return (live(c)&&[aim,land].some(p=>on(rect(c),...p)))||layout.some(([e,r,t])=>!on(r,...aim)&&"
    "(live(e)||drawn.has(t))&&[aim,land].some(p=>on(rect(live(e)?e:drawn.get(t)),...p)))?false:null;"
    "const there=now.filter(e=>[aim,land].some(p=>on(rect(e),...p)));"
    "if(there.some(e=>!opened||open(e,rect(e),on(rect(e),...land)?land:null)))return true;"
    "return still(cover)&&there.some(e=>on(rect(e),...land))});"
    "return found.includes(false)?false:found.includes(null)?null:true};"
    "const placed=target();"
    "if(mismatch&&placed!==false)return checkContext?['batch_target_mismatch',false]:'batch_target_mismatch';"
    "if(!checkContext)return placed;if(placed===false)return [placed,false];"
    # Compare reachable controls by name, kind and enabled state, ignoring node identity and position.
    "const add=(counts,key,active)=>{const signature=JSON.stringify([...key.slice(0,3),bare(key[3]),active]);"
    "counts.set(signature,(counts.get(signature)||0)+1)};const before=new Map(),after=new Map();"
    "for(const [,r,,opened,,active,key] of layout)if(opened&&r.width&&r.height&&key)add(before,key,active);"
    "for(const c of controls()){const r=rect(c);if(!r.width||!r.height||!open(c,r))continue;"
    "const key=actionKey(c);if(key)add(after,key,enabled(c))}"
    "return [placed,before.size!==after.size||[...before].some(([key,count])=>after.get(key)!==count)]}"
)
# The element at a point of a document, or the one with the focus, through its open shadow roots.
INNERMOST_JS = (
    "([x,y])=>{const find=root=>x===undefined?root.activeElement:root.elementFromPoint(x,y);let e=find(document);"
    "for(let h;e?.shadowRoot&&(h=find(e.shadowRoot))&&h!==e;)e=h;return e}"
)
# Keep the value in the frame. Only the result of the check leaves it.
FOCUSED_FIELD_JS = (
    f"point=>{{const e=({INNERMOST_JS})(point);"
    "if(!e||e.matches('iframe,frame'))return e;"
    "const value=e.matches('textarea,input:not([type]),input[type=text],input[type=search]')?e.value:null;"
    "return replace=>(e.isContentEditable||e.matches('input,textarea'))&&"
    "(!e.matches(':focus')||(replace&&value!==null&&e.value!==value))}"
)
# Translate a viewport point into an iframe's inner viewport, accounting for scale, border, and CSS padding.
FRAME_POINT_JS = (
    "(frame,[x,y])=>{const rect=frame.getBoundingClientRect(),style=getComputedStyle(frame);"
    "if(!rect.width||!rect.height||!frame.offsetWidth||!frame.offsetHeight)return null;"
    "return [(x-rect.left)*frame.offsetWidth/rect.width-frame.clientLeft-(parseFloat(style.paddingLeft)||0),"
    "(y-rect.top)*frame.offsetHeight/rect.height-frame.clientTop-(parseFloat(style.paddingTop)||0)]}"
)
# Note (Jiaxin Deng): a text field is never read as a label: its value is what the user typed (a password, a query).
BUTTONS = "button,a,input[type=submit],input[type=button],input[type=image],input[type=reset],[role=button]"
# Note (shichangs): Clicking a label activates its control, but clicking a link inside the label does not.
BUTTON_LABEL_JS = (
    "const buttonLabel=e=>{const label=up(e,'label,a[href],button,input,select,textarea,summary');"
    f"return label?.control?.matches('{BUTTONS}')?label:null}};"
)
# Whether a press on an element presses a button, and not a link, a field, a tab, a radio button or a dropdown.
PRESSES_BUTTON_JS = (
    f"(e,click)=>{{{ANCESTOR_JS}{BUTTON_LABEL_JS}if(click)e=buttonLabel(e)?.control||e;"
    "for(;e;e=e.assignedSlot||e.parentElement||e.getRootNode().host)"
    "if(e.matches('button,a,input,select,textarea,[role=button]'))return e.matches('button:not([role]),[role=button],"
    "input[type=submit],input[type=button],input[type=image]')&&!e.matches('[aria-haspopup=true],[aria-haspopup=menu],"
    "[aria-haspopup=listbox]');return false}"
)
# Roles that scripts give to rows of a list too, so a long text in one is content, not a label.
ROLES = "summary,[role=menuitem],[role=link],[role=tab],[role=switch],[role=option]"
# up() is closest() through shadow roots: from an icon component to the button around it. The label of a button component
# is in the page and only shown in its slot.
PRESSED_JS = (
    f"{ANCESTOR_JS}"
    # An icon button says what it does only to a screen reader: aria-label, aria-labelledby, title, alt, the svg's title.
    # A button inside the element has a name of its own.
    f"const own=(e,n)=>{{const b=n.closest('{BUTTONS},{ROLES}');return !b||b===e||!e.contains(b)}};"
    "const said=e=>[e,...e.querySelectorAll('[aria-label],[aria-labelledby],[title],[alt],title')]"
    ".filter(n=>own(e,n)).flatMap(n=>["
    "n.getAttribute('aria-label'),n.getAttribute('title'),n.getAttribute('alt'),n.localName==='title'?n.textContent:'',"
    "...(n.getAttribute('aria-labelledby')||'').split(/\\s+/).filter(Boolean).map(i=>n.getRootNode().getElementById(i)?.textContent)]);"
    # innerText leaves out what a slot shows.
    "const shown=e=>[e.innerText,...[...e.querySelectorAll('slot')].filter(n=>own(e,n))"
    ".flatMap(s=>s.assignedNodes({flatten:true})).map(n=>n.textContent)].map(s=>(s||'').trim()).filter(Boolean).join(' ');"
    "const t=e=>e?[...new Set([shown(e)||e.value,...said(e)]"
    f".map(s=>String(s||'').trim(){ONE_WORD}).filter(Boolean))].join(' '):'';"
    # A div made into a button by a script shows it by onclick, by taking the focus or by a pointer cursor. Its text
    # counts as a label only while it is as short as one; a field holds what the user typed. An icon inside inherits the
    # cursor, so the search goes on until something has a name.
    "const made=e=>{if(!e||e.matches('input,textarea,select')||e.isContentEditable)return null;"
    "for(;e&&e.localName!=='body';e=e.assignedSlot||e.parentElement||e.getRootNode().host)"
    f"if(e.matches('{ROLES},[onclick],[tabindex]:not([tabindex^=\"-\"])')||getComputedStyle(e).cursor==='pointer'){{"
    "if(shown(e).length>30)return null;if(/\\p{L}/u.test(t(e)))return e}return null};"
)
# The button a press would hit and its icon. The icon is null if the content does not show it (drawn by the button's own
# class, a slot or a shadow root), or if a second press could submit a form twice.
READ_ICON_JS = (
    f"e=>{{{PRESSED_JS}const button=up(e,'{BUTTONS}');"
    "if(!button||button.matches('a:not([role=button],[onclick])'))return {};"
    "const hidden=[button,...button.querySelectorAll('*')].some(n=>n.localName==='slot'||n.shadowRoot);"
    "const submits=button.form&&button.type==='submit';"
    "return {button,icon:button.firstElementChild&&!hidden&&!submits?button.innerHTML:null}}"
)
SAME_ICON_JS = "(now,first)=>!now.button||now.icon!==null&&now.button===first?.button&&now.icon===first.icon"
# A label around its dropdown contains the text of every option too. Many pages have only plain text before the dropdown.
OWN_NAMES_JS = (
    "e=>[(()=>{let n=e;while(n&&n!==document.body){if(!n.previousSibling)n=n.parentNode;"
    "else if((n=n.previousSibling).textContent.trim())return n.textContent}return ''})(),"
    "e.getAttribute('aria-label')||'',...[...e.labels].map(l=>{const c=l.cloneNode(true);"
    "c.querySelectorAll('select').forEach(s=>s.remove());return c.textContent})]"
    ".map(s=>s.replace(/\\s+/g,' ').replace(/^ | ?[:：*]* ?$/g,'')).filter(Boolean)"
)
EDITABLE = "[contenteditable]:not([contenteditable=false i])"
# Whether the value of a field is private: only that there is one goes into the prompt. Every text of the page passes hide,
# which takes out what is in private editable parts; shownText is the text of a part of the page without private fields.
PRIVATE_FIELD_JS = (
    "const labelled=e=>(e.getAttribute('aria-labelledby')||'').split(/\\s+/).filter(Boolean)"
    ".map(id=>e.getRootNode().getElementById?.(id)?.textContent||'').join(' ');"
    "const isPrivateItself=e=>e.type==='password'||/password|one-time-code|\\bcc-/i.test(e.getAttribute('autocomplete')||'')||"
    "/passw|pwd|passcode|\\b(?:pin|otp|cvv|cvc)\\b|(?:card|account).?n(?:o\\b|um)|(?:verification|security|one.?time|login|sms).?code"
    "|密码|口令|验证码|校验码|安全码|卡号/i.test([e.name,e.id,e.placeholder,e.getAttribute('aria-label'),labelled(e),"
    "...[...(e.labels||[])].map(l=>l.textContent)].join(' '));"
    f"const isPrivate=e=>{{for(;e;e=e.parentElement?.closest('{EDITABLE}'))if(isPrivateItself(e))return true;return false}};"
    f"const inPrivate=e=>isPrivate(e?.closest('{EDITABLE}'));"
    f"const privateTexts=[...document.querySelectorAll('{EDITABLE}')].filter(isPrivate).flatMap(e=>e.innerText.split('\\n'))"
    ".map(t=>t.replace(/\\s+/g,' ').trim()).filter(Boolean).sort((a,b)=>b.length-a.length);"
    # A short one, such as a digit of a code, would also be found inside other words.
    "const hide=t=>{for(const s of privateTexts)t=t===s?'(filled)':s.length>3?t.split(s).join('(filled)'):t;return t};"
    "const shownText=part=>{const walk=document.createTreeWalker(part,4);let text='';for(let n=walk.nextNode();n;n=walk.nextNode())"
    "if(!n.parentElement.closest('textarea,script,style')&&!inPrivate(n.parentElement))text+=n.data;return text};"
)
# The page's text by line, and which boxes are ticked. What is typed into a field is not in it.
PAGE_LINES_JS = (
    f"()=>{{{PRIVATE_FIELD_JS}return [...document.body.innerText.split('\\n'),"
    f"...[...document.querySelectorAll('{BOXES}')].filter(c=>c.checkVisibility())"
    ".map(c=>(c.checked||c.getAttribute('aria-checked')==='true'?'ticked: ':'not ticked: ')"
    "+(c.getAttribute('aria-label')||[...(c.labels||[])].map(l=>l.innerText).join(' ')"
    f"||{ROW_TEXT}||c.innerText))].map(l=>hide(l.replace(/\\s+/g,' ').trim())).filter(Boolean)}}"
)
# What can be clicked or filled on the screen, one line for each: its middle, kind, name and state.
LIST_CONTROLS_JS = (
    f"()=>{{{CONTROL_JS}"
    f"const listed='{CONTROLS},{CLICKABLE_PARENTS},[role=gridcell],[draggable=true],{EDITABLE},video,summary';"
    "const flat=(t,n=longest)=>{t=plain(t);return t.length>n?t.slice(0,n)+'…':t};"
    "const points=e=>/pointer|cell|grab/.test(getComputedStyle(e).cursor);"
    "const parent=e=>e.assignedSlot||e.parentElement||e.getRootNode().host;"
    # A script's own control shows itself by the cursor, which what is inside it inherits.
    "const made=e=>points(e)&&parent(e)&&!points(parent(e))&&!up(e,listed);"
    f"const field=e=>e.matches('textarea,{EDITABLE},input:not([type=checkbox],[type=radio],[type=button],"
    "[type=submit],[type=reset],[type=image],[type=range],[type=color],[type=file])');"
    "const kind=e=>e.matches('select')?'dropdown':e.matches('input[type=range]')?'slider':"
    "e.matches('input[type=checkbox]')?'checkbox':e.matches('input[type=radio]')?'radio':"
    "(e.getAttribute('role')||'').replace(/[^a-z]/g,'')||"
    "(field(e)?'field':e.matches('button,input')?'button':e.matches('a')?'link':e.matches('video')?'video':'item');"
    "const name=e=>inPrivate(e)&&!field(e)?'':flat(labelled(e))||flat(e.getAttribute('aria-label'))||"
    # The label around a dropdown holds the text of its options too.
    "flat([...(e.labels||[])].map(l=>{const c=l.cloneNode(true);c.querySelectorAll('select,textarea').forEach(n=>n.remove());"
    "return c.textContent}).join(' '))||(field(e)||e.matches('select')?'':flat(renderedText(e)))||"
    "(e.matches('input[type=button],input[type=submit],input[type=reset]')?flat(e.value):'')||"
    "flat(e.placeholder||e.title||e.querySelector('[alt],[aria-label]')?.getAttribute('alt')||"
    "e.querySelector('[aria-label]')?.getAttribute('aria-label')||e.querySelector('svg title')?.textContent||e.name);"
    "const state=e=>{const s=[],on=a=>e.getAttribute('aria-'+a),box=e.matches('input[type=checkbox],input[type=radio]');"
    "if(e.matches('select')){const chosen=e.selectedOptions;"
    "s.push('now '+(chosen.length>1?selectedLabels(chosen):JSON.stringify(flat(chosen[0]?.label))));"
    "const most=100,left=e.options.length-most;"
    "s.push('options '+[...e.options].slice(0,most).map(o=>flat(o.label)).join(' | ')+(left>0?` | and ${left} more`:''))}"
    "else if(e.matches('input[type=range]'))s.push(`now ${+e.value} (${+(e.min||0)} to ${+(e.max||100)})`);"
    "else if(field(e)){const v=e.value??e.innerText;"
    "s.push(isPrivate(e)?(v?'filled':'empty'):flat(v)?'now '+JSON.stringify(flat(v)):'empty')}"
    # A label hides what the control itself says, such as the date on a button that is called "Start date".
    "else if(!box&&!inPrivate(e)){const own=flat(renderedText(e));if(/[\\p{L}\\p{N}]/u.test(own)&&!name(e).includes(own))s.push('now '+JSON.stringify(own))}"
    "if(box?e.checked:on('checked')==='true')s.push('checked');else if(box||on('checked')==='false')s.push('not checked');"
    "if(on('pressed'))s.push(on('pressed')==='true'?'on':'off');"
    "if(on('selected')==='true'||(on('current')||'false')!=='false')s.push('selected');"
    "if(e.matches('details>summary'))s.push(e.parentElement.open?'open':'closed');"
    "if(on('expanded'))s.push(on('expanded')==='true'?'open':'closed');"
    "let focus=document.activeElement;while(focus?.shadowRoot?.activeElement)focus=focus.shadowRoot.activeElement;"
    "if(focus===e&&e!==document.body)s.push('focused');"
    "if(e.matches(':disabled')||e.closest('[aria-disabled=\"true\"],[inert]'))s.push('greyed out');return s.join(', ')};"
    # Of controls with one name, each is told apart by the largest part of the page that has no other of them.
    "const place=(e,same)=>{let best=null;for(let p=parent(e);p&&p!==document.body;p=parent(p)){"
    "if(same.some(o=>o!==e&&p.contains(o)))break;best=p}"
    "if(best&&inPrivate(best))return '';"
    "const t=best&&flat(best.innerText,1e4);return t&&t.length<=300&&t!==name(e)?flat(t):''};"
    "const found=[];for(const root of roots())for(const e of root.querySelectorAll('*')){"
    "if(!e.matches(listed)&&!made(e)||e.matches('body,iframe'))continue;"
    # A label stands for its box only where the box itself is hidden.
    "let of=e;if(e.matches('label')){of=e.control;if(!of)continue;const b=rect(of);if(b.width>4&&b.height>4&&open(of,b))continue}"
    "const r=rect(e);if(r.width<4||r.height<4)continue;let x=r.x+r.width/2;const y=r.y+r.height/2;"
    "if(x<0||y<0||x>=innerWidth||y>=innerHeight||!open(e,r)||found.some(f=>f.of===of))continue;"
    # A link inside the label takes the click. Try the wider side of the label instead.
    f"if(of!==e&&of.matches('{BOXES}')&&e.querySelector('a[href]')){{"
    "const at=x=>up(under(x,y).at(-1),'label,a[href]'),hit=at(x);"
    "if(hit?.matches('a[href]')){const b=rect(hit);"
    "x=b.left-r.left>r.right-b.right?(r.left+b.left)/2:(b.right+r.right)/2;"
    "if(at(x)!==e)continue}}"
    "const called=name(of)||name(e);"
    "found.push({of,x,y,name:called})}"
    "found.sort((a,b)=>Math.abs(a.y-b.y)>8?a.y-b.y:a.x-b.x);const names=new Map();"
    "for(const f of found)names.set(f.name,[...(names.get(f.name)||[]),f.of]);"
    "return found.slice(0,most).map(f=>{listedControls.add(f.of);"
    "const same=names.get(f.name);const by=same.length>1||!f.name?place(f.of,same):'';"
    "return [f.x,f.y,kind(f.of),f.name,by,state(f.of)]})}"
)
# Inputs and controls that take a click or press rather than typed text.
NON_TEXT_CONTROLS = (
    "button,select,"
    "input[type=button],input[type=submit],input[type=reset],"
    "input[type=checkbox],input[type=radio],input[type=range],"
    "input[type=color],input[type=file],input[type=image]"
)
# The kind of control that a click gave the focus to, and where a slider stands, as numbers only: a page must not write into the prompt.
CLICKED_CONTROL_JS = (
    "point=>{let root=document,e=document.activeElement,hit=document.elementFromPoint(...point);const roots=[];"
    "while(e&&e===hit&&e.shadowRoot){const next=e.shadowRoot.activeElement,over=e.shadowRoot.elementFromPoint(...point);"
    "if(!next||!over)break;root=e.shadowRoot;roots.push(root);e=next;hit=over}"
    "if(!e?.contains(hit))return null;"
    "const slider=(now,low,high)=>['slider',`${+now} (${+(low||0)} to ${+(high||100)})`];"
    "if(e.matches('input[type=range]'))return slider(e.value,e.min,e.max);"
    "if(e.matches('[role=slider][aria-valuenow]'))return slider(e.ariaValueNow,e.ariaValueMin,e.ariaValueMax);"
    f"if(e.matches('input,textarea')&&!e.matches('{NON_TEXT_CONTROLS}')&&!e.readOnly)return ['field',''];"
    "if(e.isContentEditable&&hit.isContentEditable&&document.hasFocus()&&e.hasAttribute('contenteditable')&&"
    "getComputedStyle(hit).webkitUserModify!=='read-only'&&"
    "hit.checkVisibility({opacityProperty:true,visibilityProperty:true})&&"
    f"!hit.closest('{CONTROLS},summary,[role=link],[role=slider],[aria-readonly=true i],[aria-disabled=true i]')){{"
    "const caret=roots.length?document.caretPositionFromPoint?.(...point,{shadowRoots:roots}):document.caretPositionFromPoint?.(...point);"
    "const selection=root.getSelection?.()||getSelection();"
    "if(caret&&selection?.isCollapsed&&e.contains(caret.offsetNode)&&"
    "selection.focusNode===caret.offsetNode&&selection.focusOffset===caret.offset)return ['editor','']}"
    "return null}"
)

# Note (Jiaxin Deng): each segment is sampled on its own, so corners stay sharp, also where the letter is not repeated. Lengths start
# again at each M, as rounding in a longer path moved the points, and a path that came in parts was drawn differently.
STROKES_JS = r"""d=>{const path=document.createElementNS('http://www.w3.org/2000/svg','path');
const counts={M:2,L:2,H:1,V:1,C:6,S:4,Q:4,T:2},number=/[-+]?(\d+\.?\d*|\.\d+)(e[-+]?\d+)?/gi,parts=[];
for(let [command,name] of d.matchAll(/([a-df-z])[^a-df-z]*/gi)){const count=counts[name.toUpperCase()],values=command.match(number)||[];
if(!count)parts.push(command);else for(let i=0;i+count<=values.length;i+=count){parts.push(name+values.slice(i,i+count).join(' '));
name={M:'L',m:'l'}[name]||name}}
const at=length=>{const p=path.getPointAtLength(length);return [p.x,p.y]};const strokes=[];let data='',from=0;
for(const part of parts){if(part[0]==='M'){data='';from=0}data+=part;path.setAttribute('d',data);const to=path.getTotalLength();
if(/m/i.test(part[0]))strokes.push([]);const stroke=strokes.at(-1);if(to>from){if(!stroke.length)stroke.push(at(from+.01));
const steps=Math.ceil((to-from)/Math.max(4,Math.min(16,(to-from)/12)));
for(let i=1;i<=steps;i++)stroke.push(at(from+(to-from)*i/steps));from=to}}return strokes.filter(s=>s.length)}"""

# A canvas or svg with enough of it on the screen to draw on.
BIG_JS = """const big=e=>{const r=e.getBoundingClientRect();
return Math.min(r.right,innerWidth)-Math.max(r.left,0)>=200&&Math.min(r.bottom,innerHeight)-Math.max(r.top,0)>=150};"""
# Whether every point is on such an area and not on a control. A clear layer over the area, as whiteboards have, is fine.
ON_AREA_JS = (
    f"points=>{{{BIG_JS}{PRESSED_JS}return points.every(p=>{{const e=({INNERMOST_JS})(p);"
    "const area=document.elementsFromPoint(...p).map(n=>n.closest('canvas,svg')).find(n=>n&&big(n));"
    f"return !!area&&!up(e,'{BUTTONS},input,select,textarea,label')&&(area.contains(e)||!made(e))}})}}"
)
# note (guoeho): :is() ignores unsupported selectors. A page can shadow CSS.supports.
OPEN_SELECT_JS = (
    "e=>{for(let root=e?.getRootNode()||document;root;root=root.host?.getRootNode()){"
    "const field=root.querySelector('select:is(:open)');if(field||root===document)return field}}"
)
ANY_OPEN_SELECT_JS = (
    "()=>{const find=root=>{const found=root.querySelector('select:is(:open)');"
    "if(found)return found;for(const element of root.querySelectorAll('*')){"
    "if(element.shadowRoot){const nested=find(element.shadowRoot);if(nested)return nested}}"
    "return null};return find(document)}"
)
# The document and where all such areas under a point are. The page may have moved if the first one is not among them later.
# Note (Jiaxin Deng): whiteboards change the address and add a layer with each stroke, so neither means that the page moved.
AREA_PLACES_JS = (
    f"p=>{{{BIG_JS}const areas=document.elementsFromPoint(...p).map(n=>n.closest('canvas,svg')).filter(n=>n&&big(n));"
    "return [performance.timeOrigin,areas.map(n=>n.getBoundingClientRect()).map(r=>[r.x,r.y,r.width,r.height])]}"
)
# How far the page goes on below and above the screen: the page itself, or a part of it that scrolls. That is the part under
# the pointer, else the one in the middle, else the first that has more; its middle comes last, for the wheel.
BEYOND_JS = (
    "()=>{const page=document.scrollingElement,middle=e=>{const r=e.getBoundingClientRect();"
    "return e===page?[innerWidth/2,innerHeight/2]:[(Math.max(r.left,0)+Math.min(r.right,innerWidth))/2,(Math.max(r.top,0)+Math.min(r.bottom,innerHeight))/2]};"
    "const more=e=>e.scrollHeight>e.clientHeight+40&&(e===page||/auto|scroll/.test(getComputedStyle(e).overflowY));"
    "const up=e=>{for(;e&&e!==page;e=e.parentElement)if(more(e))return e;return more(page)?page:null};"
    "const at=up([...document.querySelectorAll(':hover')].pop()),mid=up(document.elementFromPoint(innerWidth/2,innerHeight/2));"
    "const e=at&&at!==page?at:mid||[...document.querySelectorAll('body *')].find(n=>more(n)&&n.checkVisibility()"
    "&&n.contains(document.elementFromPoint(...middle(n))))||page;"
    "return [Math.round(e.scrollHeight-e.clientHeight-e.scrollTop),Math.round(e.scrollTop),...middle(e)]}"
)
# The text above and below what the screen shows of the page and of its parts that scroll, a line for each row, with the
# values of its fields; and the text of closed parts, one line for each.
UNSEEN_JS = (
    "()=>{const flat=plain,parts=new Map();"
    "const walk=document.createTreeWalker(document.body,5),range=document.createRange(),rows={above:[],below:[]};"
    "for(let n=walk.nextNode(),count=0;n&&count<20000;n=walk.nextNode(),count++){let text='',e=n;"
    "if(n.nodeType===3){e=n.parentElement;if(!n.data.trim()||e.closest('select,textarea,script,style')||e.closest('details:not([open])')&&!e.closest('summary')||inPrivate(e))continue;text=flat(n.data)}"
    "else if(n.matches('select')){const options=n.selectedOptions,first=flat(options[0]?.label);"
    "text=options.length>1?{first,options}:first}"
    "else if(n.matches('input[type=checkbox],input[type=radio]'))text=n.checked?'(checked)':'(not checked)';"
    "else if(n.matches('textarea,input:not([type=password],[type=hidden])'))text=isPrivate(n)&&n.value?'(filled)':flat(n.value)||'(empty)';else continue;"
    "if(!text)continue;if(e===n)range.selectNode(n);else range.selectNodeContents(n);const r=range.getBoundingClientRect(),y=r.y+r.height/2;"
    "if(!r.height||!r.width)continue;let side=y<0?'above':y>=innerHeight?'below':'';"
    "if(!side)for(let p=e;p&&p!==document.body;p=p.parentElement){"
    "if(!parts.has(p))parts.set(p,p.scrollHeight>p.clientHeight+8&&/auto|scroll/.test(getComputedStyle(p).overflowY)&&p.getBoundingClientRect());"
    "const c=parts.get(p);if(c)side=y<c.top?'above':y>c.bottom?'below':side}"
    "if(!side||!e.checkVisibility({visibilityProperty:true,opacityProperty:true}))continue;"
    "let option=n.nodeType===3?e.closest('[role=option]'):null;"
    "if(option&&option.closest('[role=listbox]')?.getAttribute('aria-multiselectable')!=='true')option=null;"
    "if(option&&!listedControls.has(option)&&option.getAttribute('aria-selected')==='true'){"
    "listedControls.add(option);text={first:text}}"
    "const last=rows[side].at(-1);if(last&&last.option===option&&Math.abs(last.y-y)<=8)last.parts.push(text);"
    "else rows[side].push({y,option,parts:[text]})}"
    # Reserve the space already used by other rows before expanding a multiple selection.
    """
    const lines=part=>{
        if(!part.some(row=>row.parts.some(item=>typeof item!=='string')))return part.map(row=>row.parts.join(' | '));
        const size=text=>text?JSON.stringify(text).length+1:0;
        let spare=limit+1;
        for(const row of part)for(const item of row.parts)spare-=size(item.first??item);
        return part.map(row=>row.parts.map(item=>{
            if(typeof item==='string')return item;
            const original=size(item.first),available=original+Math.max(0,spare);
            let value=item.options?selectedLabels(item.options,available-2):'(selected) '+item.first;
            if(size(value)>available)value=item.options&&item.first?'…':item.first;
            spare+=original-size(value);
            return value;
        }).filter(Boolean).join(' | ')).filter(Boolean);
    };
    """
    "const closed=[...document.querySelectorAll('details:not([open])>summary,[aria-expanded=false][aria-controls]')].filter(e=>e.checkVisibility())"
    ".map(e=>{const part=e.matches('summary')?e.parentElement:document.getElementById(e.getAttribute('aria-controls'));"
    "const name=flat(shownText(e)),text=part?flat(shownText(part)):'';return [name,e.matches('summary')?flat(text.slice(name.length)):text]})"
    ".filter(([,text])=>text).map(([name,text])=>`${name}: ${text.slice(0,400)}`);"
    "return [lines(rows.above),lines(rows.below),closed]}"
)
# Use the same DOM nodes for both lists so an option partly in view gets its state only once.
PAGE_LIST_JS = (
    f"([most,longest,limit])=>{{{PRIVATE_FIELD_JS}const listedControls=new Set();"
    r"""
    const plain=t=>hide(String(t||'').replace(/\s+/g,' ').trim());
    const selectedLabels=(options,room)=>{
        let text=options.length+' selected';
        for(let i=0;i<options.length;i++){
            const label=plain(options[i].label);
            if(label.length>longest)return text+'…';
            const next=text+(i?', ':': ')+JSON.stringify(label);
            if(next.length>longest||(room!==undefined&&JSON.stringify(next).length>room))return text+'…';
            text=next;
        }
        return text;
    };
    """
    f"return [({LIST_CONTROLS_JS})(),({UNSEEN_JS})()]}}"
)
# Which of draw, hold and select the page needs. The names of buttons that show only a picture count as its words.
OFFERS_JS = (
    f"([hold,clicked,selected])=>{{{BIG_JS}const e=({INNERMOST_JS})([]);"
    f"const picker=e?.matches('iframe,frame')||({OPEN_SELECT_JS})(e);"
    "const menu='select:enabled:not([multiple])',visible=s=>{if(s.size>1||s.closest('[inert],[aria-disabled=true i]')||"
    "!s.checkVisibility?.({opacityProperty:true,visibilityProperty:true}))return false;"
    "const r=s.getBoundingClientRect();return document.elementFromPoint(r.left+r.width/2,r.top+r.height/2)===s};"
    "const field=document.activeElement;let count=0;"
    "return [picker?'picker':(clicked&&field?.matches(menu)&&visible(field)&&"
    "field.closest('dialog[open],[role=dialog],[role=alertdialog]')||selected&&"
    "[...document.querySelectorAll(menu)].some(s=>visible(s)&&++count===2))&&'menu',"
    "[...document.querySelectorAll('canvas,svg')].some(big)&&'draw',"
    "RegExp(hold,'i').test(document.body?.innerText+' '+[...document.querySelectorAll('[aria-label],[title]')]"
    ".map(e=>(e.ariaLabel||'')+' '+e.title).join(' '))&&'hold']}"
)


# Note (Jiaxin Deng): no "never repeat it": deleting three mails with one toolbar button is three real presses.
SUBMITS = (
    "button:not([type=button]):not([type=reset]),input[type=submit],input[type=image]"
)
TEXT_INPUTS = (
    "input:not([type=checkbox]):not([type=radio]):not([type=reset]):not([type=button])"
)
# The controls from which Enter submits their form in Chromium: a select, and every input but a plain button, a reset
# button and the color and file kinds, which open a picker. A text area and an editable region take the line break.
# A select that shows one line does so on macOS; elsewhere Enter opens its list.
# Only from a field that takes text is the first submit button the one: when it is disabled, nothing is pressed. The
# other controls press the first one that is not disabled, and without one their Enter does not submit.
ENTER_SUBMITS = "input:not([type=reset]):not([type=button]):not([type=color]):not([type=file]),select"
# Note (Shichang Liao): Enter in a field uses the first associated submit button in tree order, even outside the form.
PRESS_TARGET_JS = (
    f"{PRESSED_JS}{BUTTON_LABEL_JS}const pressTarget=(e,enter,click)=>{{const submits='{SUBMITS}';"
    "if(click)e=buttonLabel(e)?.control||e;"
    f"const field=enter&&e?.matches('{ENTER_SUBMITS}')&&!e.matches(submits);"
    "const text=field&&/^(text|search|email|url|tel|password|number)$/.test(e.type);"
    "const first=field&&e.form?[...e.form.getRootNode().querySelectorAll(submits)]"
    ".find(control=>control.form===e.form&&(text||!control.matches(':disabled'))):null;"
    "const form=text||first||e?.matches(submits)?e.form:null;"
    f"const target=field&&form?first:up(e,'{BUTTONS}')||made(e);"
    "return {target,form}};"
)
# Whether the field is an input that the page says searches: of a search kind, or in a form that names GET as its method.
# Not next to a longer text in the same form or search region, and not when anything names another method.
# Note (Jiaxin Deng): a form that names no method is not one of them. Chat boxes are such forms, and "等等，不对。" in
# doubt went out with Enter in 5 of 6 of them.
ENTER_SEARCHES_JS = (
    f"e=>{{if(!e.matches('{TEXT_INPUTS}')||e.matches('{SUBMITS}'))return false;"
    "const form=e.form,region=e.closest('[role=search]');"
    "if([form,region].some(r=>r?.querySelector('textarea,[contenteditable]:not([contenteditable=false])')))return false;"
    "const said=(node,name)=>(node.getAttribute(name)||'').toLowerCase(),other=v=>v&&v!=='get';"
    f"if(form&&(other(said(form,'method'))||[...form.getRootNode().querySelectorAll('{SUBMITS}')]"
    ".some(b=>b.form===form&&other(said(b,'formmethod')))))return false;"
    "return !!form&&said(form,'method')==='get'||e.type==='search'||e.matches('[role=searchbox]')||!!region}"
)
ADDRESSES_JS = (
    f"e=>{{{ANCESTOR_JS}{BUTTON_LABEL_JS}const s='{TEXT_INPUTS}:not([type=submit]):not([type=password])';"
    f"const control=buttonLabel(e)?.control||up(e,'{BUTTONS},input,textarea,select');"
    "const form=control?.form;let fields;"
    "if(form)fields=[...Reflect.get(HTMLFormElement.prototype,'elements',form)].filter(f=>f.matches(s));"
    "else{let n=e;while(n&&!n.querySelector(s))n=n.parentElement;fields=[...n?.querySelectorAll(s)||[]]}"
    "return fields.filter(f=>f.checkVisibility())"
    '.flatMap(f=>f.value.match(/[^\\s,;<>"]+@[^\\s,;<>"]+/g)||[])}'
)

ANNOTATE_JS = r"""({ kind, text, note }) => {
  const slot = Symbol.for("sglive.annotations");
  if (kind === "clear") {
    window[slot]?.clear();
    return;
  }
  if (window[slot]) return window[slot].mark(kind, text, note);
  const key = "sglive-ink";
  const records = [];
  let frame = 0,
    host,
    sheet,
    layer,
    observer,
    mutations,
    events,
    marks;

  function locate(text) {
    const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT | NodeFilter.SHOW_ELEMENT);
    const nodes = [];
    const shown = new WeakMap();
    const hiddenInDetails = (el) => {
      for (let d = el.closest("details:not([open])"); d; d = d.parentElement?.closest("details:not([open])")) {
        const sum = d.querySelector(":scope > summary");
        if (!sum || !sum.contains(el)) return true;
      }
      return false;
    };
    const isVisible = (el) => {
      if (!el) return false;
      let ok = shown.get(el);
      if (ok !== undefined) return ok;
      if (hiddenInDetails(el)) ok = false;
      else {
        let box = el;
        while (box && getComputedStyle(box).display === "contents") box = box.parentElement;
        ok =
          !!box &&
          (box === el
            ? el.checkVisibility({ visibilityProperty: true, opacityProperty: true })
            : getComputedStyle(el).visibility === "visible" && box.checkVisibility({ opacityProperty: true }));
      }
      shown.set(el, ok);
      return ok;
    };
    let str = "";
    let previousBlock;
    for (let n; (n = walker.nextNode());) {
      if (n.nodeType === Node.ELEMENT_NODE) {
        if (n.tagName === "BR" && isVisible(n)) previousBlock = null;
        continue;
      }
      const el = n.parentElement;
      if (!n.data || !isVisible(el)) continue;
      // Preserve words split by inline formatting, but not words across paragraphs.
      let block = el;
      while (block !== document.body && ["inline", "contents"].includes(getComputedStyle(block).display))
        block = block.parentElement;
      if (nodes.length && block !== previousBlock) str += " ";
      previousBlock = block;
      nodes.push({ n, start: str.length });
      str += n.data;
    }
    const words = text
      .trim()
      .split(/\s+/)
      .map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
    if (!words[0]) throw Error("Empty text");
    const pattern = new RegExp(words.join("\\s+"), "g");
    let index = 0;
    for (const match of str.matchAll(pattern)) {
      const i = match.index,
        end = i + match[0].length;
      while (nodes[index + 1]?.start <= i) index++;
      const a = nodes[index];
      while (nodes[index + 1]?.start < end) index++;
      const b = nodes[index];
      const range = new Range();
      range.setStart(a.n, i - a.start);
      range.setEnd(b.n, end - b.start);
      if (lines(range).some((r) => r.y > 0 && r.y < innerHeight && r.left < innerWidth && r.right > 0))
        return range;
    }
    throw Error("No visible match for the requested text");
  }

  function lines(range) {
    let result = [];
    for (const r of range.getClientRects()) {
      if (!r.width || !r.height) continue;
      const prev = result.at(-1);
      if (
        prev &&
        Math.abs(prev.y - (r.top + r.height / 2)) < r.height * 0.35 &&
        r.left <= prev.right + 4 &&
        r.right >= prev.left - 4
      ) {
        prev.left = Math.min(prev.left, r.left);
        prev.right = Math.max(prev.right, r.right);
        prev.h = Math.max(prev.h, r.height);
      } else result.push({ left: r.left, right: r.right, y: r.top + r.height / 2, h: r.height });
    }
    // Range rectangles include text scrolled out of an overflow container.
    const common = range.commonAncestorContainer;
    let parent = common.nodeType === Node.ELEMENT_NODE ? common : common.parentElement;
    for (; parent && parent !== document.body && result.length; parent = parent.parentElement) {
      const { overflowX, overflowY, display } = getComputedStyle(parent);
      if (display === "inline" || display === "contents") continue;
      if (overflowX === "visible" && overflowY === "visible") continue;
      const box = parent.getBoundingClientRect();
      if (overflowY !== "visible") result = result.filter((r) => r.y >= box.top && r.y <= box.bottom);
      if (overflowX !== "visible") {
        for (const row of result) {
          row.left = Math.max(row.left, box.left);
          row.right = Math.min(row.right, box.right);
        }
        result = result.filter((r) => r.left < r.right);
      }
    }
    return result;
  }

  function mount() {
    host = document.createElement("sglive-ink");
    host.style.cssText =
      "all:initial!important;position:fixed!important;inset:0!important;pointer-events:none!important;z-index:2147483647!important;overflow:hidden!important";
    layer = host.attachShadow({ mode: "open" });
    sheet = document.createElement("style");
    sheet.textContent = "::highlight(sglive-ink){background-color:#87caff45}";
    if (CSS.highlights && window.Highlight && !CSS.highlights.has(key)) {
      marks = new Highlight();
      CSS.highlights.set(key, marks);
      document.head.append(sheet);
    }
    document.documentElement.append(host);
    events = new AbortController();
    for (const type of ["scroll", "resize", "load"]) {
      window.addEventListener(type, schedule, { capture: true, passive: true, signal: events.signal });
    }
    observer = new ResizeObserver(schedule);
    observer.observe(document.body);
    // Reflow can move a range without resizing the body. The overlay lives outside it.
    mutations = new MutationObserver(schedule);
    mutations.observe(document.documentElement, { attributes: true, attributeFilter: ["class", "style"] });
    mutations.observe(document.body, {
      subtree: true,
      childList: true,
      characterData: true,
      attributes: true,
      attributeFilter: ["class", "style", "hidden", "open"],
    });
  }

  function schedule() {
    if (!frame && records.length) frame = requestAnimationFrame(render);
  }

  function render() {
    frame = 0;
    // Range coordinates already include the page's CSS zoom.
    host.style.setProperty("zoom", 1 / document.documentElement.currentCSSZoom, "important");
    const content = document.createDocumentFragment();
    const width = document.documentElement.clientWidth;
    const height = innerHeight;
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.style.cssText = "position:absolute;inset:0;width:100%;height:100%";
    content.append(svg);
    function stroke(d, color, size, blur = 0) {
      const path = document.createElementNS(svg.namespaceURI, "path");
      path.setAttribute("d", d);
      path.setAttribute("fill", "none");
      path.setAttribute("stroke", color);
      path.setAttribute("stroke-width", size);
      path.setAttribute("stroke-linecap", "round");
      if (blur) path.style.filter = "blur(" + blur + "px)";
      svg.append(path);
    }
    const occupied = [];
    for (const { range, kind, note } of records) {
      const all = lines(range);
      const rows = all.filter((r) => r.y >= 0 && r.y <= height && r.right > 0 && r.left < width);
      if (!rows.length) continue;
      if (kind === "ring") {
        // A loose loop around the entire range, including offscreen lines.
        const l = Math.min(...all.map((r) => r.left)) - 13;
        const t = Math.min(...all.map((r) => r.y - r.h / 2)) - 10;
        const w = Math.max(...all.map((r) => r.right)) + 13 - l;
        const h = Math.max(...all.map((r) => r.y + r.h / 2)) + 10 - t;
        const p = (u, v) => l + w * u + " " + (t + h * v);
        const d = `M${p(0.74, 0.012)} C${p(0.52, -0.027)} ${p(0.054, -0.043)} ${p(0.015, 0.081)}
          C${p(-0.007, 0.15)} ${p(-0.006, 0.83)} ${p(0.013, 0.912)}
          C${p(0.046, 1.058)} ${p(0.862, 1.006)} ${p(0.961, 0.956)}
          C${p(1.015, 0.929)} ${p(1.006, 0.116)} ${p(0.973, 0.064)}
          C${p(0.94, 0.012)} ${p(0.69, -0.047)} ${p(0.582, 0.017)}`;
        stroke(d, "#78c7ff70", 5, 2.6);
        stroke(d, "#349cebe0", 2.25);
        svg.lastChild.setAttribute("fill", "#8ed4ff16");
        stroke(`M${p(0.59, 0.024)} Q${p(0.65, -0.019)} ${p(0.79, 0.033)}`, "#2e94da96", 1);
      }
      if (kind === "arrow") {
        const row = rows[0];
        const x = (row.left + row.right) / 2;
        const dir = width - x >= 120 + Math.min(170, note.length * 16) || x < width / 2 ? 1 : -1;
        const v = row.y > 90 ? -1 : 1;
        const y = row.y + v * (row.h / 2 + 4);
        const p = (a, b) => x + dir * a + " " + (y + v * b);
        const d = `M${p(108, 55)} C${p(76, 61)} ${p(26, 53)} ${p(0, 0)}
          M${p(1, 16)} Q${p(-1, 8)} ${p(0, 0)} Q${p(7, 3)} ${p(15, 8)}`;
        stroke(d, "#75caff88", 4.5, 2.3);
        stroke(d, "#238fe7", 2.5);
        stroke(`M${p(0, 1)} Q${p(19, 42)} ${p(58, 49)}`, "#389be4b0", 1);
        if (note) {
          const label = document.createElement("div");
          label.textContent = note;
          label.style.cssText =
            "position:absolute;overflow-wrap:anywhere;max-width:184px;color:#1477ba;font:500 15px system-ui;text-shadow:0 0 3px white;writing-mode:horizontal-tb;top:" +
            (y + v * 55 - 12) +
            "px;" +
            (dir > 0 ? "left:" : "right:") +
            ((dir > 0 ? x : width - x) + 115) +
            "px";
          content.append(label);
        }
        continue;
      }
      if (kind !== "ring")
        for (const { left: l, right: r, y, h } of rows) {
          stroke(
            `M${l + 2} ${y}H${r - 2}`,
            kind === "highlight" && !marks ? "#85ccff77" : "#83cdff40",
            h * 0.88,
            3,
          );
          if (kind !== "circle") continue;
          // Two unequal arcs with a short overlapping, tapered pen exit.
          const x = (l + r) / 2,
            a = (r - l) / 2 + 6,
            b = h * 0.62;
          const p = (u, v) => x + a * u + " " + (y + b * v);
          const d = `M${p(0.46, -0.92)} C${p(-0.15, -1.27)} ${p(-1.04, -0.91)} ${p(-1, 0.1)}
          C${p(-0.96, 1.32)} ${p(0.96, 1.21)} ${p(1, -0.03)}
          C${p(1.02, -0.76)} ${p(0.36, -1.21)} ${p(-0.21, -0.94)}`;
          stroke(d, "#57afff56", 3.4, 1.7);
          stroke(d, "#3299e8ed", 1.85);
          stroke(`M${p(0.63, -0.85)} Q${p(0.25, -1.23)} ${p(-0.44, -0.81)}`, "#3299e8ad", 0.85);
        }
      if (!note) continue;
      const { right, y, h: lineHeight } = rows[0];
      const label = document.createElement("div");
      label.textContent = note;
      label.style.cssText =
        "position:absolute;box-sizing:border-box;width:max-content;max-width:min(184px,90vw);padding:5px 10px;background:#edf8fff5;color:#116293;border-left:2px solid #69baff;border-radius:2px 8px 8px 2px;box-shadow:0 3px 12px #195f9220;font:500 14px/1.5 system-ui;overflow-wrap:anywhere;writing-mode:horizontal-tb";
      content.append(label);
      occupied.push({ label, right, y, lineHeight });
    }
    layer.replaceChildren(content);
    let bottom = 5;
    for (const { label, right, y, lineHeight } of occupied.sort((a, b) => a.y - b.y)) {
      const w = label.offsetWidth,
        h = label.offsetHeight;
      const x = Math.max(6, Math.min(width - w - 10, right + 13));
      const above = y - lineHeight / 2 - 12 - h;
      const top = Math.min(
        height - h - 6,
        Math.max(bottom, above >= bottom ? above : y + lineHeight / 2 + 12),
      );
      bottom = top + h + 6;
      label.style.left = x + "px";
      label.style.top = top + "px";
      const end = Math.max(x + 4, Math.min(x + w - 5, right + 12));
      const sign = top < y ? -1 : 1;
      const start = y + sign * lineHeight * 0.53;
      stroke(
        `M${right - 5} ${start} Q${right + 3} ${start + sign * 7} ${end} ${sign < 0 ? top + h - 2 : top + 2}`,
        "#5cb3efcc",
        1.35,
      );
    }
  }

  function clear() {
    cancelAnimationFrame(frame);
    events.abort();
    observer.disconnect();
    mutations.disconnect();
    if (marks && CSS.highlights.get(key) === marks) CSS.highlights.delete(key);
    host.remove();
    sheet.remove();
    delete window[slot];
  }

  function mark(kind, text, note) {
    const range = locate(text);
    if (!host) mount();
    records.push({ range, kind, note });
    if (kind === "highlight") marks?.add(range);
    window[slot] = { mark, clear };
    schedule();
  }
  mark(kind, text, note);
}"""
