"""The JavaScript that reads and marks the page."""

from __future__ import annotations

from gateway.executor.targets import BOXES

# Note (Jiaxin Deng): static on purpose; an animated mark changes the frame during settle, so frame prefill would miss.
MARK_JS = """([x,y])=>{document.getElementById('__sglive_mark')?.remove();if(x===null)return;
const m=document.createElement('div');m.id='__sglive_mark';
m.style.cssText=`position:fixed;left:${x-14}px;top:${y-14}px;width:28px;height:28px;border:3px solid #ff3b30;
border-radius:50%;box-sizing:border-box;pointer-events:none;z-index:2147483647`;document.documentElement.appendChild(m)}"""
CONTROLS = "a,button,input,select,textarea,label,[role=button]"
# A checkbox or radio without a label of its own is named by the row it stands in.
ROW_TEXT = (
    f"(c.matches('{BOXES}')&&!(c.labels&&c.labels.length)&&!c.getAttribute('aria-label')?"
    "((c.closest('li,tr,[role=row],[role=listitem]')||c.parentElement||{}).innerText||''):'')"
)
CONTROL_TEXT = (
    "[c.innerText,c.value,c.placeholder,c.getAttribute('aria-label'),c.name,c.id,c.title,"
    f"c.labels?[...c.labels].map(l=>l.innerText).join(' '):'',{ROW_TEXT}].filter(Boolean).join(' ')"
)
DESCRIBE_JS = (
    f"([x,y,kind])=>{{const e=document.elementFromPoint(x,y);if(!e)return null;const c=e.closest('{CONTROLS}')||e;"
    f"return {{tag:c.tagName.toLowerCase(),control:c!==e||e.matches('{CONTROLS}'),kind:!kind||!!e.closest(kind),"
    f"text:{CONTROL_TEXT}.slice(0,300)}}}}"
)
SNAP_JS = (
    f"([x,y,words,radius,kind])=>{{let best=null,bs=1e9;for(const c of document.querySelectorAll(kind||'{CONTROLS}')){{"
    "const r=c.getBoundingClientRect();if(!r.width||!r.height)continue;"
    f"const t={CONTROL_TEXT}.toLowerCase();const k=t.match(/[a-z0-9]+/g)||[];"
    "if(!words.every(w=>/^[a-z0-9]+$/.test(w)?k.includes(w):t.includes(w)))continue;"
    "const d=Math.hypot(Math.max(r.left-x,0,x-r.right),Math.max(r.top-y,0,y-r.bottom));"
    "const h=document.elementFromPoint(r.x+r.width/2,r.y+r.height/2);if(!h||!(c===h||c.contains(h)))continue;"
    # A control with no words beyond the name ("Save", not "Save as template") wins over a nearer one.
    "const sc=d+(k.filter(w=>w.length>2).every(w=>words.includes(w))?0:radius);"
    "if(d<=radius&&sc<bs){bs=sc;best=[r.x+r.width/2,r.y+r.height/2];}}return best}"
)
# What each control was on the screenshot: its place, its text with its row's, and whether a click reached its middle.
# Open shadow roots and frames of the same origin are searched too; a frame counts from its own corner.
CONTROL_JS = (
    "const ROWS='li,tr,[role=row],[role=listitem]',row=new Map(),lists=new Map();"
    # The label of a button component is in the page and only shown in its slot.
    "const said=e=>e.textContent+[...e.querySelectorAll('slot')].flatMap(s=>s.assignedNodes({flatten:true}))"
    ".map(n=>n.textContent).join('');const own=e=>e.tagName+said(e);"
    # The row of a button in a shadow root can be outside it.
    "const rowOf=e=>{for(;e;e=e.getRootNode().host){const r=e.closest(ROWS);if(r)return r}return null};"
    # Outside a marked row, the parent stands for the row, unless it is the page itself or holds controls of one name,
    # as a list of rows does: text that changes anywhere in those says nothing about this control.
    f"const list=p=>{{if(!lists.has(p)){{const names=[...p.querySelectorAll('{CONTROLS}')].map(own);"
    "lists.set(p,p===p.ownerDocument.body||new Set(names).size<names.length)}return lists.get(p)};"
    "const around=e=>rowOf(e)||(e.parentElement&&!list(e.parentElement)?e.parentElement:null);"
    "const text=e=>{const r=around(e);if(r&&!row.has(r))row.set(r,said(r));return own(e)+'|'+(r?row.get(r):'')};"
    # A frame can be drawn larger or smaller than the page in it.
    "const corner=f=>{const r=f.getBoundingClientRect(),sx=r.width/f.offsetWidth||1,sy=r.height/f.offsetHeight||1;"
    "return [r.x+f.clientLeft*sx,r.y+f.clientTop*sy,sx,sy]};"
    "const whole=(e,r=e.getBoundingClientRect())=>{for(let w=e.ownerDocument.defaultView;w&&w!==window;w=w.parent){"
    "const [x,y,sx,sy]=corner(w.frameElement);r=new DOMRect(r.x*sx+x,r.y*sy+y,r.width*sx,r.height*sy)}return r};"
    "const cut=(a,b)=>{const x=Math.max(a.left,b.left),y=Math.max(a.top,b.top);return new DOMRect(x,y,"
    "Math.max(0,Math.min(a.right,b.right)-x),Math.max(0,Math.min(a.bottom,b.bottom)-y))};"
    # Where the content of an element can be seen: in a frame or a scrolled list, only what that has not cut off.
    "const shown=new Map(),inside=e=>{if(!shown.has(e)){let box=within(e);const {overflow,display}=getComputedStyle(e);"
    "if(e.contentDocument){const [x,y,sx,sy]=corner(e);"
    "box=cut(box,whole(e,new DOMRect(x,y,e.clientWidth*sx,e.clientHeight*sy)))}"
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
    "const open=(e,r,p)=>under(...(p||[r.x+r.width/2,r.y+r.height/2])).some(h=>e.contains(h));"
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
    f"([layout,points,eased,again,checkContext])=>{{{CONTROL_JS}{WORDS_JS}{ACTIONABLE_JS}"
    "const on=(r,x,y)=>x>=r.left&&x<r.right&&y>=r.top&&y<r.bottom;"
    "const bare=t=>t.replace(/\\d+/g,'0');"
    # Whether the text of a row, more than the control's own, only grew in one place after its start.
    "const grown=(was,now,name)=>{const [a,b,own]=[was,now,name].map(t=>bare(t).replace(/\\s/g,''));let i=0;"
    "while(i<a.length&&a[i]===b[i])i++;return again&&i>0&&a!==own&&b.slice(i).endsWith(a.slice(i))};"
    "let current;const controls=()=>current??=all();const target=()=>{"
    "const found=points.map(([aim,land])=>{const path=under(...land),cover=path.at(-1);"
    "const still=e=>{const before=layout.seen.get(e);if(!before||!on(before[0],...land))return false;"
    "const [name,old,visible,label]=before[1],[next,now,seen]=mark(e);"
    "return bare(next)===bare(name)&&seen===visible&&(bare(now)===bare(old)||grown(old,now,label))};"
    "const [c,,old,opened,name]=layout.filter(([e,r])=>on(r,...aim)&&"
    "(!e.matches('video,canvas')||e===cover))"
    ".sort(([,a,,p],[,b,,q])=>q-p||a.width*a.height-b.width*b.height)[0]||[];"
    # Where there is no control, a frame or a shadow root is known by its place, as a video is. On the look after a skip,
    # what stayed there is in place whatever is beside it: that can be a text that is still being written.
    "if(!c){const stayed=still(path[0]);"
    "return !(again&&stayed)&&renamed(layout.words,words(),...aim,eased)?false:stayed||null}"
    "const live=e=>e.isConnected&&!!e.ownerDocument.defaultView;const was=new Map(layout.map(([e,,t])=>[e,t]));"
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
    "const placed=target();if(!checkContext)return placed;if(placed===false)return [placed,false];"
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

# note (Songyi Li): Keep the original nodes so a replacement or a jump past the next box cannot redirect the remaining keys.
AUTO_ADVANCE_JS = """(first, text) => {
    if (!first.matches('input:focus')) return null;
    const type = first.type, form = first.form;
    const usable = field => field?.matches('input:enabled') && !field.readOnly &&
        field.type === type && field.form === form && field.maxLength > 0 &&
        field.isConnected && field.checkVisibility({visibilityProperty:true, opacityProperty:true});
    const nextBox = field => {
        const wrapper = field.parentElement;
        if (!wrapper?.matches('div,span,label') || wrapper.childElementCount !== 1)
            return field.nextElementSibling;
        const next = wrapper.nextElementSibling;
        return next?.localName === wrapper.localName && next.childElementCount === 1 ? next.firstElementChild : null;
    };
    const steps = [], filled = [];
    let field = first, value = '';
    for (const character of text) {
        if (value && value.length === field.maxLength) {
            filled.push({field, value});
            field = nextBox(field);
            value = '';
        }
        if (!value && (!usable(field) || field.value)) return null;
        if (value.length + character.length > field.maxLength) return null;
        steps.push({field, value, limit:field.maxLength, character});
        value += character;
    }
    if (field === first) return null;
    steps.push({field, value, limit:field.maxLength});
    const next = value.length === field.maxLength ? nextBox(field) : null;
    const following = usable(next) && !next.value ? next : null;
    let blockRedirect;
    return async ([index, timeout]) => {
        if (blockRedirect) window.removeEventListener('beforeinput', blockRedirect, true);
        const {field, value, limit, character} = steps[index];
        const previous = steps[index - 1];
        if (previous && previous.field !== field) {
            if (previous.field.matches(':focus')) {
                await new Promise(resolve => {
                    const root = previous.field.getRootNode();
                    function finish() {
                        clearTimeout(timer);
                        root.removeEventListener('focus', finish, true);
                        resolve();
                    }
                    const timer = setTimeout(finish, timeout);
                    root.addEventListener('focus', finish, true);
                });
            }
            if (nextBox(previous.field) !== field ||
                previous.field.value !== previous.value + previous.character) return false;
        }
        if (index === steps.length - 1 && !filled.every(box =>
            box.field.isConnected && box.field.value === box.value)) return false;
        if (!usable(field) || field.maxLength !== limit || field.value !== value) return false;
        if (!field.matches(':focus')) {
            // A shorter code can leave focus in the next empty box after the last requested digit.
            return !character && following && nextBox(field) === following && usable(following) &&
                following.matches(':focus') && !following.value;
        }
        if (character) {
            // A keydown handler can redirect the browser's default insertion before the next focus check.
            blockRedirect = event => {
                if (event.isTrusted && event.inputType === 'insertText' && event.data === character &&
                    event.composedPath()[0] !== field) event.preventDefault();
            };
            window.addEventListener('beforeinput', blockRedirect,
                {capture:true, once:true, signal:AbortSignal.timeout(timeout)});
        }
        return true;
    };
}"""

# Note (Jiaxin Deng): a text field is never read as a label: its value is what the user typed (a password, a query).
BUTTONS = "button,a,input[type=submit],input[type=button],input[type=image],input[type=reset],[role=button]"
# Whether a press on an element presses a button, and not a link, a field, a tab, a radio button or a dropdown.
PRESSES_BUTTON_JS = (
    "e=>{for(;e;e=e.assignedSlot||e.parentElement||e.getRootNode().host)"
    "if(e.matches('button,a,input,select,textarea,[role=button]'))return e.matches('button:not([role]),[role=button],"
    "input[type=submit],input[type=button],input[type=image]')&&!e.matches('[aria-haspopup=true],[aria-haspopup=menu],"
    "[aria-haspopup=listbox]');return false}"
)
# Roles that scripts give to rows of a list too, so a long text in one is content, not a label.
ROLES = "summary,[role=menuitem],[role=link],[role=tab],[role=switch],[role=option]"
# up() is closest() through shadow roots: from an icon component to the button around it. The label of a button component
# is in the page and only shown in its slot.
PRESSED_JS = (
    "const up=(e,s)=>{for(;e;e=e.assignedSlot||e.parentElement||e.getRootNode().host)if(e.matches(s))return e;return null};"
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
    ".map(s=>String(s||'').trim()).filter(Boolean))].join(' '):'';"
    # A div made into a button by a script shows it by onclick, by taking the focus or by a pointer cursor. Its text
    # counts as a label only while it is as short as one; a field holds what the user typed. An icon inside inherits the
    # cursor, so the search goes on until something has a name.
    "const made=e=>{if(!e||e.matches('input,textarea,select')||e.isContentEditable)return null;"
    "for(;e&&e.localName!=='body';e=e.assignedSlot||e.parentElement||e.getRootNode().host)"
    f"if(e.matches('{ROLES},[onclick],[tabindex]:not([tabindex^=\"-\"])')||getComputedStyle(e).cursor==='pointer'){{"
    "if(shown(e).length>30)return null;if(/\\p{L}/u.test(t(e)))return e}return null};"
)
# A label around its dropdown contains the text of every option too. Many pages have only plain text before the dropdown.
OWN_NAMES_JS = (
    "e=>[(()=>{let n=e;while(n&&n!==document.body){if(!n.previousSibling)n=n.parentNode;"
    "else if((n=n.previousSibling).textContent.trim())return n.textContent}return ''})(),"
    "e.getAttribute('aria-label')||'',...[...e.labels].map(l=>{const c=l.cloneNode(true);"
    "c.querySelectorAll('select').forEach(s=>s.remove());return c.textContent})]"
    ".map(s=>s.replace(/\\s+/g,' ').replace(/^ | ?[:：*]* ?$/g,'')).filter(Boolean)"
)
# The page's text by line, and which boxes are ticked. What is typed into a field is not in it.
PAGE_LINES_JS = (
    "()=>[...document.body.innerText.split('\\n'),"
    f"...[...document.querySelectorAll('{BOXES}')].filter(c=>c.checkVisibility())"
    ".map(c=>(c.checked||c.getAttribute('aria-checked')==='true'?'ticked: ':'not ticked: ')"
    "+(c.getAttribute('aria-label')||[...(c.labels||[])].map(l=>l.innerText).join(' ')"
    f"||{ROW_TEXT}||c.innerText))].map(l=>l.replace(/\\s+/g,' ').trim()).filter(Boolean)"
)
# The kind of control that a click gave the focus to, and where a slider stands, as numbers only: a page must not write into the prompt.
CLICKED_CONTROL_JS = (
    "point=>{const e=document.activeElement;if(!e?.contains(document.elementFromPoint(...point)))return null;"
    "const slider=(now,low,high)=>['slider',`${+now} (${+(low||0)} to ${+(high||100)})`];"
    "if(e.matches('input[type=range]'))return slider(e.value,e.min,e.max);"
    "if(e.matches('[role=slider][aria-valuenow]'))return slider(e.ariaValueNow,e.ariaValueMin,e.ariaValueMax);"
    "if(e.matches('textarea,input:not([type=button],[type=submit],[type=checkbox],[type=radio])'))return ['field',''];"
    "return null}"
)

# Note (Jiaxin Deng): each command of the path is sampled on its own, so its corners stay sharp.
STROKES_JS = """d=>{const path=document.createElementNS('http://www.w3.org/2000/svg','path');
const at=length=>{const p=path.getPointAtLength(length);return [p.x,p.y]};const strokes=[];let data='',from=0;
for(const part of d.match(/[a-df-z][^a-df-z]*/gi)||[]){data+=part;path.setAttribute('d',data);const to=path.getTotalLength();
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
# Which of draw and hold the page needs. The names of buttons that show only a picture count as its words.
OFFERS_JS = (
    f"hold=>{{{BIG_JS}return [[...document.querySelectorAll('canvas,svg')].some(big)&&'draw',"
    "RegExp(hold,'i').test(document.body?.innerText+' '+[...document.querySelectorAll('[aria-label],[title]')]"
    ".map(e=>(e.ariaLabel||'')+' '+e.title).join(' '))&&'hold']}"
)


# Note (Jiaxin Deng): no "never repeat it": deleting three mails with one toolbar button is three real presses.
SUBMITS = "button:not([type=button]):not([type=reset]),input[type=submit]"
TEXT_INPUTS = (
    "input:not([type=checkbox]):not([type=radio]):not([type=reset]):not([type=button])"
)
# The email addresses in the text fields next to a button: those in the smallest part of the page that has the button and a field.
ADDRESSES_JS = (
    f"e=>{{const s='{TEXT_INPUTS}:not([type=submit]):not([type=password])';"
    "let n=e;while(n&&!n.querySelector(s))n=n.parentElement;"
    "return [...n?.querySelectorAll(s)||[]].filter(f=>f.checkVisibility())"
    '.flatMap(f=>f.value.match(/[^\\s,;<>"]+@[^\\s,;<>"]+/g)||[])}'
)
