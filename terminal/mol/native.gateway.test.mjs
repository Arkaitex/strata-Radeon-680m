import test from "node:test";
import assert from "node:assert/strict";
import http from "node:http";
import {once} from "node:events";
import {createGateway} from "./gateway.mjs";
async function listen(s){s.listen(0,"127.0.0.1");await once(s,"listening");return s.address().port;}
const stop=s=>new Promise(resolve=>{s.close(resolve);s.closeAllConnections();});
test("native gateway sends named mixtures, explicit base and rejects inventory changes",async t=>{
  let names=["coding","math"];const requests=[];
  const backend=http.createServer(async(req,res)=>{
    res.setHeader("Content-Type","application/json");
    if(req.url==="/arkaitex/mol/inventory")return res.end(JSON.stringify({backend:"strata-peft-v1",names}));
    if(req.url!=="/v1/chat/completions"){res.statusCode=404;return res.end("{}");}
    let data="";for await(const b of req)data+=b;
    requests.push(JSON.parse(data));
    res.end(JSON.stringify({choices:[{message:{content:"ok"}}]}));
  });
  const port=await listen(backend);t.after(()=>stop(backend));
  const cfg={backend:"strata-peft-v1",upstream_port:port,port:port===8081?8082:8081,max_active:2,max_total_scale:1.5,adapters:[
    {name:"coding",path:"code",group:"coding",scale:.8,enabled:true,tasks:["coding"],keywords:["debug"]},
    {name:"math",path:"math",group:"math",scale:.7,enabled:true,tasks:["math"],keywords:["equation"]}]};
  const key="native-test-key-12345";
  const gateway=await createGateway(cfg,{apiKey:key});
  const gp=await listen(gateway);t.after(()=>stop(gateway));
  const chat=(content,extra={})=>fetch("http://127.0.0.1:"+gp+"/v1/chat/completions",{method:"POST",headers:{Authorization:"Bearer "+key,"Content-Type":"application/json"},body:JSON.stringify({model:"strata",messages:[{role:"user",content}],...extra})});
  let r=await chat("debug equation");assert.equal(r.status,200);await r.text();
  assert.deepEqual(requests[0].lora,{coding:.8,math:.7});
  assert.equal("cache_prompt" in requests[0],false);
  r=await chat("hello");assert.equal(r.status,200);await r.text();
  assert.equal(requests[1].lora,"none");
  r=await chat("debug",{lora:"none"});assert.equal(r.status,400);await r.text();
  r=await chat([{type:"image_url",image_url:{url:"data:..."}}]);assert.equal(r.status,400);await r.text();
  names=["coding","other"];r=await chat("debug");assert.equal(r.status,502);await r.text();
  assert.equal(requests.length,2);
});
