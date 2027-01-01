#!/usr/bin/env python3
from __future__ import annotations
import argparse, hashlib, json, re
from pathlib import Path
POLICIES=('default','relax','dynamic')
def sha256(p):
    if not p.is_file(): return None
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def tree_sha(root):
    h=hashlib.sha256()
    for p in sorted(x for x in root.rglob('*') if x.is_file() and '.git' not in x.parts and not any(k in x.parts for k in ('build','build_cache','build_out','output'))):
        rel=p.relative_to(root).as_posix().encode(); h.update(len(rel).to_bytes(8,'big')); h.update(rel); h.update(bytes.fromhex(sha256(p)))
    return h.hexdigest()
def val(path,key):
    if not path.is_file(): return None
    pat=re.compile(r'^'+re.escape(key)+r'(?::[^=]+)?=(.*)$')
    for line in path.read_text(errors='replace').splitlines():
        m=pat.match(line)
        if m: return m.group(1)
    return None
def files(root,name): return sorted({p for p in root.rglob(name) if p.is_file()})
def audit(root):
    rows=[]
    for policy in POLICIES:
        src=root/policy; build=src/'csrc'/'build'; cache=build/'CMakeCache.txt'; inv=src/'build-invocation.txt'; status=val(inv,'build_status') or 'UNKNOWN'
        runs=[{'path':str(p.relative_to(src)),'sha256':sha256(p),'bytes':p.stat().st_size} for p in files(src,'*.run')]
        sos=[{'path':str(p.relative_to(src)),'sha256':sha256(p),'bytes':p.stat().st_size} for p in files(src,'libcust_opapi.so')]
        syms=[]
        for s in sos:
            p=src/s['path'];
            import subprocess
            q=subprocess.run(['nm','-D','--defined-only',str(p)],capture_output=True,text=True)
            syms += [x for x in q.stdout.splitlines() if 'aclnnFusedQuantLightningIndexerAvsgMatch' in x]
        compile_files=files(src,'compile_commands.json')
        cmake_policy=val(cache,'AVSG_STRIPE_POLICY')
        fp=hashlib.sha256(f'{policy}|{cmake_policy}|{tree_sha(src)}|{inv.read_text(errors="replace") if inv.is_file() else ""}'.encode()).hexdigest()
        rows.append({'policy':policy,'status':status,'exit_code':val(inv,'exit_code'),'build_dir':str(build),'source_tree_sha256':tree_sha(src),'cmake_policy':cmake_policy,'cache_dir':val(cache,'VLLM_ASCEND_BUILD_CACHE_DIR'),'cmake_home':val(cache,'CMAKE_HOME_DIRECTORY'),'build_invocation_sha256':sha256(inv),'compile_commands': [{'path':str(p.relative_to(src)),'sha256':sha256(p)} for p in compile_files], 'run_artifacts':runs,'vendor_opapi_artifacts':sos,'exported_symbols':syms,'policy_fingerprint':fp})
    valid_runs=[x['sha256'] for r in rows for x in r['run_artifacts'] if x['sha256']]
    valid_sos=[x['sha256'] for r in rows for x in r['vendor_opapi_artifacts'] if x['sha256']]
    built=[r for r in rows if r['status']=='PASS']
    return {'schema':'avsg-stripe-policy-build-audit-v2','policies':rows,'built_policy_count':len(built),'distinct_run_hashes':len(set(valid_runs)),'distinct_opapi_hashes':len(set(valid_sos)),'collision_detected':len(valid_runs)>1 and len(set(valid_runs))<len(valid_runs) or len(valid_sos)>1 and len(set(valid_sos))<len(valid_sos),'execution':'static_file_audit_only'}
def main():
    p=argparse.ArgumentParser(); p.add_argument('root',type=Path); p.add_argument('--output',type=Path,required=True); a=p.parse_args(); r=audit(a.root); a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps(r,indent=2,sort_keys=True)+'\n'); print(json.dumps({'built_policy_count':r['built_policy_count'],'statuses':{x['policy']:x['status'] for x in r['policies']},'distinct_run_hashes':r['distinct_run_hashes'],'distinct_opapi_hashes':r['distinct_opapi_hashes'],'collision_detected':r['collision_detected'],'output':str(a.output)},sort_keys=True))
if __name__=='__main__': main()
