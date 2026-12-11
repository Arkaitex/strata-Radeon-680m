// Arkaitex request-level mixture of LoRAs; deterministic CPU-side routing.
function validateConfig(c) {
  if (!c || typeof c !== "object" || Array.isArray(c)) throw Error("config must be an object");
  const integer=(v,min,max)=>Number.isInteger(v)&&v>=min&&v<=max;
  const finite=(v,min,max)=>typeof v==="number"&&Number.isFinite(v)&&v>=min&&v<=max;
  if (!integer(c.upstream_port,1,65535)||!integer(c.port,1,65535)||c.port===c.upstream_port) throw Error("invalid/distinct ports required");
  if (!integer(c.max_active,1,4)||!finite(c.max_total_scale,0.01,4)) throw Error("invalid mixture limits");
  if (!Array.isArray(c.adapters)||!c.adapters.length||c.adapters.length>64) throw Error("adapters must contain 1–64 entries");
  if(c.backend!==undefined&&!['llama.cpp','strata-peft-v1'].includes(c.backend)) throw Error('unknown MoL backend');
  if(c.backend==='strata-peft-v1'&&c.adapters.length>16) throw Error('native PEFT supports at most 16 resident adapters');
  const names=new Set(),paths=new Set();
  for(const a of c.adapters){
    if(!a||typeof a!=="object"||typeof a.name!=="string"||!(/^[a-z0-9_-]{1,64}$/).test(a.name)||names.has(a.name)) throw Error("invalid/duplicate adapter name");
    if(typeof a.path!=="string"||!a.path||paths.has(a.path)) throw Error("invalid/duplicate adapter path");
    if(!finite(a.scale,0.01,1.5)||typeof a.group!=="string"||!(/^[a-z0-9_-]{1,64}$/).test(a.group)||typeof a.enabled!=="boolean") throw Error("invalid adapter scale/group/enabled");
    for(const k of ["tasks","keywords"]){if(!Array.isArray(a[k])||a[k].some(v=>typeof v!=="string"||!v.trim()||v.length>80)||a[k].length>64) throw Error("invalid "+k);}
    if(a.tasks.some(t=>!(/^[a-z0-9_-]{1,64}$/).test(t)||t==="base")) throw Error("invalid task");
    names.add(a.name);paths.add(a.path);
  }
  return c;
}

function bindAdapters(config,loaded) {
  if(!Array.isArray(loaded)||loaded.length!==config.adapters.length) throw Error("backend adapter inventory does not match config");
  const ids=new Set(), paths=new Map();
  for(const a of loaded){
    if(!a||!Number.isSafeInteger(a.id)||a.id<0||ids.has(a.id)||typeof a.path!=="string"||paths.has(a.path)) throw Error("invalid backend adapter inventory");
    ids.add(a.id);paths.set(a.path,a.id);
  }
  return config.adapters.map(a=>{
    if(!paths.has(a.path)) throw Error("adapter not loaded at configured path: "+a.name);
    return {...a,id:paths.get(a.path)};
  });
}

function bindNativeAdapters(config, inventory) {
  if(inventory?.backend!=='strata-peft-v1'||!Array.isArray(inventory.names)||inventory.names.length!==config.adapters.length||new Set(inventory.names).size!==inventory.names.length) throw Error('native adapter inventory mismatch');
  return config.adapters.map((a,id)=>{if(!inventory.names.includes(a.name))throw Error('native adapter not loaded: '+a.name);return {...a,id};});
}

function normalize(s){return " "+s.toLowerCase().replace(/[^a-z0-9_]+/g," ").trim()+" ";}

function selectMixture(config,adapters,req){
  if(!req||typeof req!=="object"||Array.isArray(req)) throw Error("request must be an object");
  if(Object.hasOwn(req,"lora")||Object.hasOwn(req,"id_slot")) throw Error("raw lora/slot overrides are not accepted");
  if(!Array.isArray(req.messages)) throw Error("messages must be an array");
  const hint=req.mol_task;
  if(hint!==undefined&&(typeof hint!=="string"||!(hint==="base"||adapters.some(a=>a.enabled&&a.tasks.includes(hint))))) throw Error("unknown mol_task");
  const user=[...req.messages].reverse().find(m=>m&&m.role==="user");
  let input=typeof user?.content==="string"?user.content:Array.isArray(user?.content)?user.content.filter(p=>p?.type==="text"&&typeof p.text==="string").map(p=>p.text).join(" "):"";
  input=normalize(input.slice(0,8192));
  const ranked=adapters.filter(a=>a.enabled&&hint!=="base").map(a=>({a,score:hint!==undefined?(a.tasks.includes(hint)?1:0):a.keywords.reduce((n,k)=>n+Number(input.includes(normalize(k))),0)})).filter(x=>x.score>0).sort((x,y)=>y.score-x.score||(x.a.name<y.a.name?-1:x.a.name>y.a.name?1:0));
  const selected=[],groups=new Set();let total=0;
  for(const {a} of ranked){
    if(selected.length>=config.max_active) break;
    if(groups.has(a.group)||total+a.scale>config.max_total_scale+1e-9) continue;
    selected.push(a);groups.add(a.group);total+=a.scale;
  }
  const active=new Map(selected.map(a=>[a.id,a.scale]));
  const wire={...req,lora:adapters.map(a=>({id:a.id,scale:active.get(a.id)??0})).sort((a,b)=>a.id-b.id),cache_prompt:false};
  if(config.backend==='strata-peft-v1') {
    wire.lora=selected.length?Object.fromEntries(selected.map(a=>[a.name,a.scale])):'none';
    delete wire.cache_prompt;
    delete wire.n_cache_reuse;
  }
  delete wire.mol_task;
  return {wire,selected:selected.map(a=>a.name)};
}

export { validateConfig, bindAdapters, bindNativeAdapters, selectMixture };
