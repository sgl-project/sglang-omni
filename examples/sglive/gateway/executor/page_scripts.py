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
CONTROL_JS = (
    "const ROWS='li,tr,[role=row],[role=listitem]',row=new Map(),lists=new Map(),own=e=>e.tagName+e.textContent;"
    # Outside a marked row, the parent stands for the row, unless it is the page itself or holds controls of one name,
    # as a list of rows does: text that changes anywhere in those says nothing about this control.
    f"const list=p=>{{if(!lists.has(p)){{const names=[...p.querySelectorAll('{CONTROLS}')].map(own);"
    "lists.set(p,p===document.body||new Set(names).size<names.length)}return lists.get(p)};"
    "const around=e=>e.closest(ROWS)||(e.parentElement&&!list(e.parentElement)?e.parentElement:null);"
    "const text=e=>{const r=around(e);if(r&&!row.has(r))row.set(r,r.textContent);return own(e)+'|'+(r?row.get(r):'')};"
    "const open=(e,r,p)=>e.contains(document.elementFromPoint(...(p||[r.x+r.width/2,r.y+r.height/2])));"
    # A video or a canvas is a control too: it is known by its place, as its picture changes all the time.
    # It is one only where the click lands on it, not on something drawn over it.
    f"const all=()=>[...document.querySelectorAll('{CONTROLS},[contenteditable],video,canvas')];"
    # An element that holds others is known by its row alone: its text is all of theirs. A dialog that was hidden and
    # has opened is not what was there.
    "const mark=e=>{const r=e.closest(ROWS);if(r&&!row.has(r))row.set(r,r.textContent);"
    "return (e.childElementCount?'':own(e)+(e.currentSrc||e.src||''))+'|'+(r?row.get(r):'')+'|'"
    "+e.checkVisibility({opacityProperty:true,visibilityProperty:true})};"
)
# seen: every element that was drawn, with its place and its text with its row's. What lies over a control, or is none
# that is listed, is known by these.
LAYOUT_JS = (
    f"()=>{{{CONTROL_JS}const layout=all().map(c=>{{const r=c.getBoundingClientRect();"
    "return [c,r,text(c),open(c,r),own(c)]});"
    "layout.seen=new Map([...document.querySelectorAll('body,body *')].filter(e=>e.getClientRects().length)"
    ".map(e=>[e,[e.getBoundingClientRect(),mark(e)]]));return layout}"
)
# Whether the control under each point is still there and can be clicked where the click lands: false if not, null if
# there is no control to tell by. A point is where the model aimed and where the snap put it. A control drawn anew, or a
# row reused for other text, is where its text appeared since. If it is gone for good, a click may land only where no
# other control of the screenshot has taken its place. A control that stayed while its own text or its row's changed
# is another row of a list updated in place. Once eased, right after a skip or after the reply's own actions, a change
# of digits alone is a clock or a count. A parent that only stands for a row is taken less strictly: digits may always
# change in it, and once eased any of its text.
# A control a click could reach goes before one that only lies there, such as a row its list has cut off.
# What is drawn over a control, such as an icon over the end of a field, or where there is no control, is in place if the
# click lands on the element that was there, with the same text but for digits.
IN_PLACE_JS = (
    f"([layout,points,eased])=>{{{CONTROL_JS}const on=(r,x,y)=>x>=r.left&&x<r.right&&y>=r.top&&y<r.bottom;"
    "const bare=t=>t.replace(/\\d+/g,'0');"
    "const found=points.map(([aim,land])=>{const cover=document.elementFromPoint(...land),before=layout.seen.get(cover);"
    # A frame or a shadow root is known by its place, as a video is: what it shows cannot be read from here.
    "const still=!!before&&on(before[0],...land)&&bare(mark(cover))===bare(before[1]);"
    "const [c,,old,opened,name]=layout.filter(([e,r])=>on(r,...aim)&&"
    "(!e.matches('video,canvas')||e===document.elementFromPoint(...land)))"
    ".sort(([,a,,p],[,b,,q])=>q-p||a.width*a.height-b.width*b.height)[0]||[];if(!c)return still||null;"
    "const rect=e=>e.getBoundingClientRect();const was=new Map(layout.map(([e,,t])=>[e,t]));"
    "const drawn=new Map(all().filter(e=>!was.has(e)).map(e=>[text(e),e]));"
    "const same=c.isConnected&&text(c)===old?[c]:all().filter(e=>was.get(e)!==old&&text(e)===old);"
    "const digits=()=>bare(text(c))===bare(old),named=()=>own(c)===name||(eased&&bare(own(c))===bare(name));"
    "const kept=()=>named()&&(c.closest(ROWS)?eased&&digits():eased||digits());"
    "const now=same.length||!c.isConnected||!kept()?same:[c];"
    "if(!now.length)return (c.isConnected&&[aim,land].some(p=>on(rect(c),...p)))||layout.some(([e,r,t])=>!on(r,...aim)&&"
    "(e.isConnected||drawn.has(t))&&[aim,land].some(p=>on(rect(e.isConnected?e:drawn.get(t)),...p)))?false:null;"
    "const there=now.filter(e=>[aim,land].some(p=>on(rect(e),...p)));"
    "if(there.some(e=>!opened||open(e,rect(e),on(rect(e),...land)?land:null)))return true;"
    "return still&&there.some(e=>on(rect(e),...land))});"
    "return found.includes(false)?false:found.includes(null)?null:true}"
)
# The element at a point of a document, or the one with the focus, through its open shadow roots.
INNERMOST_JS = (
    "([x,y])=>{const find=root=>x===undefined?root.activeElement:root.elementFromPoint(x,y);let e=find(document);"
    "for(let h;e?.shadowRoot&&(h=find(e.shadowRoot))&&h!==e;)e=h;return e}"
)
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
# A label around its dropdown contains the text of every option too.
OWN_NAMES_JS = (
    "e=>[e.getAttribute('aria-label')||'',...[...e.labels].map(l=>{const c=l.cloneNode(true);"
    "c.querySelectorAll('select').forEach(s=>s.remove());return c.textContent})]"
    ".map(s=>s.replace(/\\s+/g,' ').replace(/^ | ?[:：*]* ?$/g,'')).filter(Boolean)"
)
FOCUSED_FIELD_JS = (
    "([x,y])=>{const e=document.elementFromPoint(x,y);return !!e&&e===document.activeElement&&"
    "e.matches('textarea,input:not([type=button],[type=submit],[type=checkbox],[type=radio])')}"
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
