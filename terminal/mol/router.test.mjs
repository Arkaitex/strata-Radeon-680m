import test from "node:test";
import assert from "node:assert/strict";
import { validateConfig,bindAdapters,selectMixture } from "./router.mjs";
const config={port:8081,upstream_port:8080,max_active:2,max_total_scale:1.5,adapters:[
{name:"code",path:"code.gguf",group:"coding",scale:.8,enabled:true,tasks:["coding"],keywords:["code","debug","python"]},
{name:"alternate",path:"alt.gguf",group:"coding",scale:.8,enabled:true,tasks:["coding"],keywords:["code"]},
{name:"math",path:"math.gguf",group:"math",scale:.7,enabled:true,tasks:["math"],keywords:["equation","math"]},
{name:"disabled",path:"disabled.gguf",group:"other",scale:.5,enabled:false,tasks:["other"],keywords:["code"]}]};
const list=[{id:4,path:"code.gguf"},{id:8,path:"alt.gguf"},{id:1,path:"math.gguf"},{id:3,path:"disabled.gguf"}];
const adapters=bindAdapters(validateConfig(config),list);
const req=(content,extra={})=>({messages:[{role:"user",content}],...extra});
const route=(content,extra={})=>selectMixture(config,adapters,req(content,extra));
test("mixture obeys groups, limit and actual inventory IDs",()=>{
  const x=route("debug python code equation");
  assert.deepEqual(x.selected,["code","math"]);
  assert.deepEqual(x.wire.lora,[{id:1,scale:.7},{id:3,scale:0},{id:4,scale:.8},{id:8,scale:0}]);
  assert.equal(x.wire.cache_prompt,false);
});
test("fallback and explicit base, exact keyword boundary",()=>{
  for(const s of ["hello","decode"])assert.deepEqual(route(s).selected,[]);
  assert.deepEqual(route("debug code",{mol_task:"base"}).selected,[]);
});
test("explicit task and content parts",()=>{
  assert.deepEqual(route("hello",{mol_task:"math"}).selected,["math"]);
  assert.deepEqual(route([{type:"text",text:"equation"}]).selected,["math"]);
  assert.equal("mol_task" in route("hello",{mol_task:"math"}).wire,false);
});
test("tool content does not route a new task",()=>{
  assert.deepEqual(route("hi",{messages:[{role:"tool",content:"debug python equation"},{role:"user",content:"hi"}]}).selected,[]);
});
test("reject invalid overrides and mismatched inventory",()=>{
  assert.throws(()=>route("x",{lora:[]}));
  assert.throws(()=>route("x",{id_slot:1}));
  assert.throws(()=>route("x",{mol_task:"other"}));
  assert.throws(()=>bindAdapters(config,list.slice(1)));
  assert.throws(()=>validateConfig({...config,max_active:0}));
});
test("scale budget",()=>{
  assert.deepEqual(selectMixture({...config,max_total_scale:1},adapters,req("debug python code equation")).selected,["code"]);
});
