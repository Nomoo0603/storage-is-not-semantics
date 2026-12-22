import json, subprocess, sys
def load_head(p): return json.loads(subprocess.run(["git","show",f"HEAD:{p}"],capture_output=True,text=True,check=True).stdout)
def diff(a,b,path=""):
    out=[]
    if isinstance(a,dict) and isinstance(b,dict):
        for k in sorted(set(a)|set(b)):
            if k not in a or k not in b: out.append(f"{path}/{k}: only in {'new' if k in b else 'committed'}"); continue
            out+=diff(a[k],b[k],f"{path}/{k}")
    elif isinstance(a,list) and isinstance(b,list) and len(a)==len(b):
        for i,(x,y) in enumerate(zip(a,b)): out+=diff(x,y,f"{path}[{i}]")
    elif a!=b: out.append(f"{path}: committed={str(a)[:80]} new={str(b)[:80]}")
    return out
for side in ("pre","post"):
    p=f"benchmark/results/transformers-ga_{side}_v3.json"
    a=load_head(p); b=json.load(open(p))
    d=diff(a,b)
    print(f"== {side}: {len(d)} differing leaves")
    for x in d[:25]: print("  ",x)
    for arm in a["arms"]:
        print(f"   {arm}: detections committed={a['arms'][arm]['detections']} new={b['arms'][arm]['detections']}")
