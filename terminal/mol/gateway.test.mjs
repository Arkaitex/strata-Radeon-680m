import test from "node:test";
import assert from "node:assert/strict";
import http from "node:http";
import { once } from "node:events";
import { createGateway } from "./gateway.mjs";
async function listen(server){
  server.listen(0,"127.0.0.1");
  await once(server,"listening");
  return server.address().port;
}
function stop(server){
  return new Promise(resolve=>{
    server.close(resolve);
    server.closeAllConnections();
  });
}
test("authenticated gateway forwards exact mixtures, SSE and base fallback; rejects inventory drift",async t=>{
  let inventory=[{id:7,path:"math.gguf",scale:0},{id:2,path:"coding.gguf",scale:0}];
  const sent=[];
  const upstream=http.createServer(async(req,res)=>{
    if(req.url==="/lora-adapters"){
      res.setHeader("Content-Type","application/json");
      return res.end(JSON.stringify(inventory));
    }
    if(req.url==="/v1/models"){
      res.setHeader("Content-Type","application/json");
      return res.end(JSON.stringify({data:[{id:"qwen"}]}));
    }
    if(req.url!=="/v1/chat/completions"){res.statusCode=404;return res.end();}
    let body="";
    for await(const c of req)body+=c;
    const wire=JSON.parse(body);sent.push(wire);
    if(wire.stream){
      res.setHeader("Content-Type","text/event-stream");
      res.write('data: {"choices":[]}\n\n');
      return res.end("data: [DONE]\n\n");
    }
    res.setHeader("Content-Type","application/json");
    res.end(JSON.stringify({choices:[]}));
  });
  const port=await listen(upstream);
  t.after(()=>stop(upstream));
  const key="integration-test-secret";
  const config={upstream_port:port,port:port===8081?8082:8081,max_active:2,max_total_scale:1.5,adapters:[
    {name:"math",path:"math.gguf",group:"math",scale:.6,enabled:true,tasks:["math"],keywords:["equation"]},
    {name:"coding",path:"coding.gguf",group:"coding",scale:.8,enabled:true,tasks:["coding"],keywords:["debug"]}]};
  const gateway=await createGateway(config,{apiKey:key});
  const gp=await listen(gateway);
  t.after(()=>stop(gateway));
  const base="http://127.0.0.1:"+gp;
  const headers={Authorization:"Bearer "+key,"Content-Type":"application/json"};
  const chat=(content,extra={})=>fetch(base+"/v1/chat/completions",{method:"POST",headers,body:JSON.stringify({model:"qwen",messages:[{role:"user",content}],...extra})});
  assert.equal((await fetch(base+"/v1/models")).status,401);
  let r=await fetch(base+"/v1/models",{headers});
  assert.deepEqual(await r.json(),{data:[{id:"qwen"}]});
  r=await chat("debug equation",{stream:true});
  assert.equal(r.status,200);
  assert.equal(r.headers.get("x-arkaitex-mol"),"coding,math");
  assert.match(await r.text(),/data: \[DONE\]/);
  assert.deepEqual(sent[0].lora,[{id:2,scale:.8},{id:7,scale:.6}]);
  assert.equal(sent[0].cache_prompt,false);
  assert.equal(sent[0].n_cache_reuse,0);
  r=await chat("debug equation",{mol_task:"base"});
  assert.equal(r.status,200);await r.text();
  assert.deepEqual(sent[1].lora,[{id:2,scale:0},{id:7,scale:0}]);
  assert.equal("mol_task" in sent[1],false);
  r=await chat("debug",{lora:[]});assert.equal(r.status,400);await r.text();
  r=await fetch(base+"/lora-adapters",{headers});assert.equal(r.status,404);await r.text();
  inventory=[{id:2,path:"coding.gguf",scale:1},{id:7,path:"math.gguf",scale:0}];
  r=await chat("debug");assert.equal(r.status,502);await r.text();
  assert.equal(sent.length,2);
});
