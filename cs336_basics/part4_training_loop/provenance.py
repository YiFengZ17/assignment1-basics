"""Record input content and code state without requiring Git on the training host."""
import hashlib
import json
import tarfile
from pathlib import Path
import subprocess

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()

def capture(root, output):
    state={}
    for name,base in [("project",root),("assignment1",root/"assignment1-basics")]:
        def git(*args):
            try:
                p=subprocess.run(["git","-C",str(base),*args],capture_output=True,text=True)
                return p.stdout if p.returncode==0 else "unavailable"
            except OSError: return "unavailable"
        state[name]={"commit":git("rev-parse","HEAD").strip(),"status":git("status","--porcelain")}
        (output/f"{name}.patch").write_text(git("diff","HEAD","--binary"),encoding="utf-8")
    paths=[]
    for base in [root/"a1-experiments/scripts",root/"assignment1-basics/cs336_basics"]:
        paths.extend(base.rglob("*.py"))
    paths.append(root/"a1-experiments/profiles.json")
    with tarfile.open(output/"source.tar.gz", "w:gz") as archive:
        for p in sorted(paths):
            archive.add(p, arcname=str(p.relative_to(root)), recursive=False)
    state["source_sha256"]={str(p.relative_to(root)):sha256(p) for p in sorted(paths)}
    state["submodules"]=subprocess.run(
        ["git","-C",str(root),"submodule","status","--recursive"],capture_output=True,text=True).stdout
    sync_manifest=root/"code-sync-manifest.json"
    if sync_manifest.exists():
        state["uploaded_from"]=json.loads(sync_manifest.read_text())
    return state
