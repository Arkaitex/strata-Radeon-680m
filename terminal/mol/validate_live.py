"""Local native MoL smoke/parity check. Compare against a separate adapter-free run."""
import argparse
import json
import os
import urllib.request
from pathlib import Path

PROMPTS=("Return exactly the result of 23*17.","Write one Python function to reverse a string.","Explain in one sentence what a compiler does.")
def call(port,path,body=None):
    key=os.environ.get("MOL_UPSTREAM_KEY")
    headers={"Content-Type":"application/json"}
    if key:headers["Authorization"]="Bearer "+key
    req=urllib.request.Request(f"http://127.0.0.1:{port}{path}",headers=headers,data=None if body is None else json.dumps(body).encode())
    with urllib.request.urlopen(req,timeout=900) as response:return json.load(response)
def answer(port,model,prompt,lora=None):
    body={"model":model,"messages":[{"role":"user","content":prompt}],"temperature":0,"seed":42,"max_tokens":128,"stream":False}
    if lora is not None:body["lora"]=lora
    r=call(port,"/v1/chat/completions",body)
    choice=r["choices"][0];m=choice["message"]
    if not (m.get("content") or m.get("reasoning_content") or m.get("tool_calls")):
        raise ValueError("empty response")
    return {"content":m.get("content"),"reasoning_content":m.get("reasoning_content"),"tool_calls":m.get("tool_calls"),"finish_reason":choice.get("finish_reason")}
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["baseline","check"]);p.add_argument("--file",required=True,type=Path)
    p.add_argument("--model",default="strata");p.add_argument("--port",type=int,default=8080)
    p.add_argument("--base-id",required=True,help="same verified model/pack hash and inference config label for both runs")
    p.add_argument("--a");p.add_argument("--b")
    args=p.parse_args()
    inv=call(args.port,"/arkaitex/mol/inventory")
    if inv.get("backend")!="strata-peft-v1":raise SystemExit("not the native MoL engine")
    if args.mode=="baseline":
        if inv["names"]:raise SystemExit("baseline must have no loaded adapters")
        result={"base_id":args.base_id,"model":args.model,"answers":[answer(args.port,args.model,p) for p in PROMPTS]}
        with args.file.open("x",encoding="utf-8") as f:json.dump(result,f,indent=2)
        print("Baseline recorded")
        return
    baseline=json.loads(args.file.read_text())
    if baseline["base_id"]!=args.base_id or baseline["model"]!=args.model:raise SystemExit("baseline identity mismatch")
    if not args.a or not args.b or args.a==args.b or not {args.a,args.b}<=set(inv["names"]):raise SystemExit("need two distinct loaded adapters")
    changed=0
    for i,prompt in enumerate(PROMPTS):
        seq=["none",{args.a:.7},{args.b:.7},{args.a:.7,args.b:.7},{args.a:.7},"none"]
        rows=[answer(args.port,args.model,prompt,mixture) for mixture in seq]
        if rows[0]!=baseline["answers"][i] or rows[0]!=rows[-1] or rows[1]!=rows[4]:
            raise SystemExit(f"FAIL: repeat/base mismatch on prompt {i+1}; do not enable native MoL")
        changed+=sum(rows[j]!=rows[0] for j in (1,2,3))
    print(f"Passed base/repeat response checks on {len(PROMPTS)} prompts; {changed} adapted responses differed.")
    if not changed:raise SystemExit("Inconclusive: no response change; verify numerical tensor parity before enabling")
    print("Response-level smoke test only: still need GPU numerical and quality/performance validation.")
if __name__=="__main__":main()
