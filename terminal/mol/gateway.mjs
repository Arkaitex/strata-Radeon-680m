// Local opt-in OpenAI-compatible gateway for llama.cpp request-local LoRA.
import http from "node:http";
import { readFile } from "node:fs/promises";
import { timingSafeEqual } from "node:crypto";
import { Readable } from "node:stream";
import { pipeline } from "node:stream/promises";
import { pathToFileURL } from "node:url";
import { validateConfig, bindAdapters, bindNativeAdapters, selectMixture } from "./router.mjs";

const MAX_BODY=8*1024*1024, MAX_IN_FLIGHT=16, TIMEOUT_MS=30*60*1000;
function reply(res,status,value){
  if(res.destroyed||res.headersSent)return;
  res.writeHead(status,{"Content-Type":"application/json","Cache-Control":"no-store"});
  res.end(JSON.stringify(value));
}
function fail(res,status,message){reply(res,status,{error:{message,type:"mol_error"}});}
function sameSecret(a,b){
  if(typeof a!=="string")return false;
  const x=Buffer.from(a),y=Buffer.from(b);
  return x.length===y.length&&timingSafeEqual(x,y);
}
async function readJson(req){
  if(!/^application\/json(?:\s*;|$)/i.test(req.headers["content-type"]??""))
    throw Object.assign(Error("application/json required"),{status:415});
  if(Number(req.headers["content-length"])>MAX_BODY)
    throw Object.assign(Error("request too large"),{status:413});
  const chunks=[];let n=0;
  for await(const chunk of req){
    n+=chunk.length;
    if(n>MAX_BODY)throw Object.assign(Error("request too large"),{status:413});
    chunks.push(chunk);
  }
  try{return JSON.parse(Buffer.concat(chunks).toString("utf8"));}
  catch{throw Object.assign(Error("invalid JSON"),{status:400});}
}
export async function createGateway(config,{apiKey,upstreamKey=""}={}){
  config=validateConfig(structuredClone(config));
  if(typeof apiKey!=="string"||apiKey.length<16)throw Error("MOL_API_KEY must contain at least 16 characters");
  const base="http://127.0.0.1:"+config.upstream_port;
  const headers=upstreamKey?{Authorization:"Bearer "+upstreamKey}:{};
  async function inventory(signal){
    const native=config.backend==="strata-peft-v1";
    const response=await fetch(base+(native?"/arkaitex/mol/inventory":"/lora-adapters"),{headers,signal,redirect:"error"});
    if(!response.ok)throw Error("backend does not expose a working LoRA inventory");
    const list=await response.json();
    if(native)return bindNativeAdapters(config,list);
    if(!Array.isArray(list)||list.some(a=>a?.scale!==0))throw Error("all backend adapters must start disabled");
    return bindAdapters(config,list);
  }
  await inventory(AbortSignal.timeout(10000));
  let active=0;
  const server=http.createServer(async(req,res)=>{
    if(!sameSecret(req.headers.authorization,"Bearer "+apiKey)){
      fail(res,401,"unauthorized");return;
    }
    if(req.method==="GET"&&req.url==="/health"){reply(res,200,{status:"gateway_ready"});return;}
    const chat=req.method==="POST"&&req.url==="/v1/chat/completions";
    const models=req.method==="GET"&&req.url==="/v1/models";
    if(!chat&&!models){fail(res,404,"unsupported route");return;}
    if(active>=MAX_IN_FLIGHT){fail(res,503,"gateway busy");return;}
    active++;
    const ac=new AbortController();
    const timer=setTimeout(()=>ac.abort(),TIMEOUT_MS);
    const close=()=>{if(!res.writableEnded)ac.abort();};
    res.once("close",close);
    try{
      let options={method:req.method,headers:{...headers},signal:ac.signal,redirect:"error"};
      if(chat){
        const body=await readJson(req);
        let selection;
        const adapters=await inventory(ac.signal);
        try{selection=selectMixture(config,adapters,body);}
        catch(e){throw Object.assign(Error(e.message),{status:400});}
        if(config.backend!=='strata-peft-v1')selection.wire.n_cache_reuse=0;
        else if(body.strata_mcp||body.messages.some(m=>Array.isArray(m?.content)&&m.content.some(p=>p?.type!=='text')))throw Object.assign(Error('experimental native MoL currently supports text requests only, without server-side MCP'),{status:400});
        options.headers["Content-Type"]="application/json";
        options.body=JSON.stringify(selection.wire);
        res.setHeader("X-Arkaitex-MoL",selection.selected.join(",")||"base");
      }
      const upstream=await fetch(base+req.url,options);
      if(!upstream.ok){
        await upstream.body?.cancel();
        fail(res,upstream.status,"inference backend rejected request; check local backend logs");
        return;
      }
      if(res.destroyed){await upstream.body?.cancel();return;}
      res.writeHead(upstream.status,{
        "Content-Type":upstream.headers.get("content-type")||"application/json",
        "Cache-Control":"no-store",
        "X-Accel-Buffering":"no"
      });
      if(upstream.body)await pipeline(Readable.fromWeb(upstream.body),res);
      else res.end();
    }catch(e){
      if(res.headersSent){res.destroy();return;}
      fail(res,e.status|| (ac.signal.aborted?504:502),e.status?e.message:"inference backend unavailable");
    }finally{
      clearTimeout(timer);res.removeListener("close",close);active--;
    }
  });
  server.requestTimeout=60000;
  server.headersTimeout=15000;
  return server;
}
async function main(){
  const path=process.argv[2];
  if(!path)throw Error("usage: node terminal/mol/gateway.mjs mol.json");
  const config=validateConfig(JSON.parse(await readFile(path,"utf8")));
  const server=await createGateway(config,{apiKey:process.env.MOL_API_KEY,upstreamKey:process.env.MOL_UPSTREAM_KEY});
  server.on("error",e=>{console.error(e.message);process.exitCode=1;});
  server.listen(config.port,"127.0.0.1",()=>console.log("MoL listening on http://127.0.0.1:"+config.port+"/v1"));
}
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href)
  main().catch(e=>{console.error(e.message);process.exitCode=1;});
