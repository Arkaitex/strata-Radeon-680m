import test from "node:test";
import assert from "node:assert/strict";
import {validateConfig,bindNativeAdapters,selectMixture} from "./router.mjs";
const cfg=validateConfig({backend:"strata-peft-v1",port:8081,upstream_port:8080,max_active:2,max_total_scale:1.5,adapters:[
{name:"code",path:"code",group:"coding",scale:.8,tasks:["coding"],keywords:["code"],enabled:true},
{name:"math",path:"math",group:"math",scale:.7,tasks:["math"],keywords:["equation"],enabled:true}]});
const inventory={backend:"strata-peft-v1",names:["math","code"]};
const a=bindNativeAdapters(cfg,inventory);
const route=(content,extra={})=>selectMixture(cfg,a,{messages:[{role:"user",content}],...extra}).wire;
test("native named mixture and base",()=>{
  assert.deepEqual(route("code equation").lora,{code:.8,math:.7});
  assert.equal(route("hello").lora,"none");
  assert.equal(route("code",{mol_task:"base"}).lora,"none");
  assert.deepEqual(route("hello",{mol_task:"math"}).lora,{math:.7});
  assert.equal("cache_prompt" in route("code"),false);
});
test("native inventory and overrides fail closed",()=>{
  assert.throws(()=>bindNativeAdapters(cfg,{...inventory,names:["code","other"]}));
  assert.throws(()=>bindNativeAdapters(cfg,{...inventory,names:["code","code"]}));
  assert.throws(()=>route("code",{lora:"none"}));
  assert.throws(()=>validateConfig({...cfg,backend:"other"}));
});
