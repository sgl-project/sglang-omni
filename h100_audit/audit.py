import json,sys
from collections import defaultdict
from pathlib import Path

def read(path):
    report=json.loads(path.read_text())
    if report["errors"] or (report["exit"] and not (report["exit"]==5 and not report["events"])):
        raise ValueError((path,report["errors"],report["exit"]))
    return report

root=Path(sys.argv[1])
items=read(root/'reference.json')['expected']
expected=dict(items)
if not expected or len(expected)!=len(items):
    raise ValueError("duplicate or empty reference")
baseline={}
for arm in "AB":
    actual={}
    devices={}
    for key in ['multi','0-serial','0-parallel','1-serial','1-parallel']:
        report=read(root/arm/(key+'.json'))
        lane=key.split('-')[-1]
        device=report['devices'].split(',')
        if lane=='multi':
            if len(device)!=2 or len(set(device))!=2 or '' in device: raise ValueError(device)
            devices=dict(enumerate(device))
        elif device!=[devices[int(key[0])]]: raise ValueError((key,device))
        events=defaultdict(list)
        for node,phase,status,xfail in report['events']:
            if node in actual or expected.get(node)!=lane or xfail or status!='passed':
                raise ValueError((arm,key,node,phase,status,xfail))
            events[node].append(phase)
        for node,phases in events.items():
            if phases!=['setup','call','teardown']: raise ValueError((node,phases))
            actual[node]=key
        if arm=='B':
            recorded=json.loads((root/'trace/attempt-1'/(key+'.json')).read_text())
            if [[e[0],e[1],e[2],e[5]] for e in recorded['events']]!=report['events']:
                raise ValueError(('trace differs',key))
    if set(expected)!=set(actual): raise ValueError(('missing', sorted(expected.keys()-actual.keys())[:3]))
    if arm=='A': baseline=(actual,devices)
    elif baseline!=(actual,devices): raise ValueError("assignment or device changed")
    print(arm,len(actual),'complete matching identities, ordered phases and pass outcomes')
