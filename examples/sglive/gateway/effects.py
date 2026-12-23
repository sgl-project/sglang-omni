"""Whether an action changed the page although the screenshots before and after it look the same."""

import asyncio
import io

from PIL import Image, ImageChops
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import Page

READ_TIMEOUT_S = 1.0
# Note (Jiaxin Deng): grey levels of a 16 px block. A light grey hover style changes one by 18, a ticked checkbox by 27.
CHANGED_BLOCK = 20
# Note (Jiaxin Deng): a scroll reaches the page with its next frame. The style attribute is left out because animations
# write it, and the value attribute because some sites copy a typed password into it.
PAGE_STATE_JS = """async()=>{
await new Promise(requestAnimationFrame);
const seen=[location.href,scrollX,scrollY];
const read=root=>{
  seen.push(root.innerText);
  for(const e of [root,...root.querySelectorAll('*')]){
    // Note (Jiaxin Deng): sites log dead clicks in undrawn elements. A drawn switch hides its checkbox, a player its audio.
    if(e.checkVisibility()||e.checked||e.paused===false){
      for(const name of e.getAttributeNames())if(name!=='style'&&name!=='value')seen.push(name,e.getAttribute(name));
      seen.push(e.scrollLeft,e.scrollTop,e.checked,e.paused,e.type==='password'?e.value?.length:e.value);
    }
    for(const child of e.shadowRoot?.children??[])read(child);
  }
};
read(document.body);
const text=seen.join('\\n');
let hash=0x811c9dc5;
for(let i=0;i<text.length;i++)hash=Math.imul(hash^text.charCodeAt(i),0x01000193);
return hash}"""
# Whether the action went to a canvas or a frame, whose contents the page state leaves out.
OPAQUE_JS = (
    "point=>!!(point?document.elementFromPoint(...point):document.activeElement)"
    "?.matches('canvas,iframe,frame')"
)


async def read_page(
    page: Page, script: str, point: tuple[float, float] | None = None
) -> int | bool | None:
    """What a script returns, or None if the page cannot be read or does not answer in time."""
    try:
        return await asyncio.wait_for(page.evaluate(script, point), READ_TIMEOUT_S)
    except (asyncio.TimeoutError, PlaywrightError):
        return None


async def page_changed(
    page: Page,
    states: tuple[int | None, int | None],
    shots: tuple[bytes, bytes],
    clicked_at: tuple[float, float] | None,
) -> bool:
    """Compares the page before and after an action by its state, and by its pixels where the state does not tell."""
    readable = None not in states
    if readable and states[0] != states[1]:
        return True
    elif readable and await read_page(page, OPAQUE_JS, clicked_at) is False:
        return False
    else:
        before, after = (
            Image.open(io.BytesIO(shot)).convert("L").resize((320, 200))
            for shot in shots
        )
        blocks = ImageChops.difference(before, after).reduce(4)
        return blocks.getextrema()[1] >= CHANGED_BLOCK
