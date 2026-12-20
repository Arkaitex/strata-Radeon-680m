"""Prepare a new native Strata MoL config from the verified Arkaitex expert pack."""
import argparse
import hashlib
import json
import re
from pathlib import Path

from gguf_to_peft import BASE, convert

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def verified(root, name, record):
    path=(root/name).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError("missing or unsafe file: "+name)
    size=path.stat().st_size
    if size!=record.get("size"):
        raise ValueError("file size mismatch: "+name)
    if record.get("sha256"):
        digest=hashlib.sha256()
        expected=record["sha256"]
    elif record.get("blob_id"):
        digest=hashlib.sha1(f"blob {size}\0".encode())
        expected=record["blob_id"]
    else:
        raise ValueError("no locked checksum: "+name)
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):digest.update(chunk)
    if digest.hexdigest()!=expected:raise ValueError("checksum mismatch: "+name)
    return path

def starter_catalog(profile, root):
    """Read a trusted local desktop profile without fetching anything."""
    profile = read(profile)
    if profile.get("backend") != "llama.cpp":
        raise ValueError("expected a desktop GGUF starter profile")
    entries, records = [], {}
    for a in profile["adapters"]:
        if not a.get("enabled"):
            continue
        name = a["name"]
        if (not re.fullmatch("[a-z0-9_-]{1,64}", name) or name in records
                or name in {"0","off","none","default"}
                or not re.fullmatch("[a-z0-9_-]{1,64}", a["group"])
                or not 0.01 <= a["scale"] <= 1.5
                or not re.fullmatch("[a-f0-9]{64}", a["sha256"])
                or a["path"] != name + ".gguf"):
            raise ValueError("invalid starter entry")
        filename = a["path"]
        path = root / filename
        if path.is_symlink() or not path.is_file():
            raise ValueError("expected local GGUF file: " + filename)
        entry = dict(a, id=name, files=[filename], format="gguf", repo="local", tasks=[])
        records[name] = dict(complete=True, repo="local",
                             files={filename:dict(size=path.stat().st_size, sha256=a["sha256"])})
        entries.append(entry)
    return (dict(base=BASE, adapters=entries), dict(base=BASE, adapters=records),
            profile["max_active"], profile["max_total_scale"])


def prepare(pack,config,out,ids,upstream_port,port,profile=None,max_active=None):
    pack=pack.resolve();out=out.resolve()
    if out.exists():raise ValueError("output directory must not already exist")
    if profile:
        catalog, lock, limit, total = starter_catalog(profile, pack)
        if ids is None:
            ids = list(lock["adapters"])
    else:
        catalog=read(pack/"manifest.json")
        lock=read(pack/"adapters/download-lock.json")
        limit, total = 1, 1.5
        if not ids:
            raise ValueError("choose adapters with --adapters")
    if max_active is not None:
        limit = max_active
    if type(limit) is not int or not 1 <= limit <= 4 or not 0.01 <= total <= 4:
        raise ValueError("invalid mixture limits")
    if catalog.get("base")!=BASE or lock.get("base")!=BASE:
        raise ValueError("wrong base model")
    entries={a["id"]:a for a in catalog["adapters"]}
    if not 1<=len(ids)<=16 or len(set(ids))!=len(ids):raise ValueError("select 1–16 distinct adapter IDs")
    cfg=read(config)
    if not isinstance(cfg.get("args"),list) or not all(isinstance(a,str) for a in cfg["args"]):
        raise ValueError("need an existing native Strata run config with string args")
    for arg in cfg["args"]:
        key=arg.split("=",1)[0]
        if key in ("--lora","--lora-scaled","--layer-split","--loop-adapter","--pipeline-windows","--batch","--slots","--expert-parallel-device"):
            raise ValueError("remove incompatible or ambiguous engine option before preparing: "+arg)
    if cfg.get("lora_presets") or (cfg.get("sampling") or {}).get("lora") is not None:
        raise ValueError("remove preexisting LoRA presets/defaults")
    if not 1<=port<=65535 or not 1<=upstream_port<=65535 or port==upstream_port:
        raise ValueError("invalid distinct ports")
    planned=[];groups=set()
    for id in ids:
        a=entries[id];entry=lock["adapters"].get(id,{})
        if not entry.get("complete") or entry.get("repo")!=a["repo"]:
            raise ValueError("adapter not downloaded: "+id)
        if a["format"] not in ("gguf","peft"):
            raise ValueError("requires a separate recurrent runtime: "+id)
        if a["group"] in groups:raise ValueError("choose only one adapter per conflict group")
        groups.add(a["group"])
        root=pack if profile else pack/"adapters"/id
        files={name:verified(root,name,entry["files"][name]) for name in a["files"]}
        if a["format"]=="peft":
            c=read(files["adapter_config.json"])
            if c.get("peft_type")!="LORA" or c.get("base_model_name_or_path")!=BASE:
                raise ValueError("PEFT config does not declare the exact Qwen4 base: "+id)
            if not files["adapter_model.safetensors"].is_file():raise ValueError("missing PEFT weights")
        planned.append((a,files))
    out.mkdir(parents=True,exist_ok=False)
    adapters=[]
    for a,files in planned:
        id=a["id"]
        if a["format"]=="gguf":
            path=out/"converted"/id
            convert(next(path_ for name,path_ in files.items() if name.endswith(".gguf")),path)
        else:path=files["adapter_model.safetensors"].parent
        cfg["args"] += ["--lora", f"{id}={path}:0"]
        adapters.append({"name":id,"path":str(path),"group":a["group"],"scale":a["scale"],"enabled":True,"tasks":a["tasks"],"keywords":a["keywords"]})
    cfg["args"] += ["--pipeline-windows","0"]
    cfg["lazy_load"]=False
    mol={"backend":"strata-peft-v1","upstream_port":upstream_port,"port":port,"max_active":limit,"max_total_scale":total,"adapters":adapters}
    (out/"strata-mol.json").write_text(json.dumps(cfg,indent=2)+"\n",encoding="utf-8")
    (out/"mol.local.json").write_text(json.dumps(mol,indent=2)+"\n",encoding="utf-8")
    print("Generated native configs; no model or server was started:",out)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pack",required=True,type=Path);p.add_argument("--config",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path);p.add_argument("--adapters",nargs="+")
    p.add_argument("--starter-profile",type=Path,help="trusted desktop JSON, with --pack pointing to the downloaded adapters directory")
    p.add_argument("--max-active",type=int,choices=range(1,5))
    p.add_argument("--upstream-port",type=int,default=8080);p.add_argument("--port",type=int,default=8081)
    a=p.parse_args();prepare(a.pack,a.config,a.out,a.adapters,a.upstream_port,a.port,a.starter_profile,a.max_active)
