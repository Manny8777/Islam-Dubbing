const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const source = fs.readFileSync(path.join(__dirname,'../web/app.js'),'utf8');
const section = (start,end) => source.slice(source.indexOf(start),source.indexOf(end,source.indexOf(start)));
const esc = value => String(value ?? '').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));

test('subscription connections have their own sign-in controls and only offer connected models',()=>{
  const state = {models:[],modelLabels:{},draft:{}};
  const ctx = vm.createContext({state,esc});
  vm.runInContext(section('function modelLabel(','let panelSaveTimer'),ctx);
  vm.runInContext(section('function subscriptionConnections(','async function refreshSubscriptions('),ctx);
  let html = ctx.subscriptionConnections({gemini:{installed:true,node_installed:true},chatgpt:{accounts:[]}});
  assert.match(html,/Continue with ChatGPT/);
  assert.match(html,/Sign in with Google/);
  assert.doesNotMatch(html,/id="useSubscriptionModel"/);
  assert.doesNotMatch(html,/api_key|access_token|refresh_token/);
  state.models = ['subscription:gemini/gemini-current-high','subscription:gemini/gemini-current-low','subscription:gemini','subscription:chatgpt/test-model'];
  state.modelLabels['subscription:gemini/gemini-current-low'] = 'Gemini Low · Google subscription';
  state.modelLabels['subscription:chatgpt/test-model'] = 'Test model · ChatGPT subscription';
  html = ctx.subscriptionConnections({gemini:{installed:true,connected:true},
    chatgpt:{connected:true,active:'account',accounts:[{id:'account',label:'<private@example.invalid>'}]}});
  assert.match(html,/Use for proofreading and translation/);
  assert.match(html,/Test model · ChatGPT subscription/);
  assert.match(html,/Gemini Low · Google subscription/);
  assert.match(html,/data-user-content/);
  assert.match(html,/&lt;private@example.invalid&gt;/);
});

async function choose(running) {
  const calls = [], notices = [];
  const use = {disabled:false,isConnected:true};
  const state = {jobId:'clip',job:{id:'clip'},draft:{},models:[]};
  const ctx = vm.createContext({state,collectDrawer(){},
    $:selector=>selector==='#useSubscriptionModel'?use:selector==='#subscriptionModel'?{value:'subscription:gemini'}:null,
    $$:()=>[],enc:encodeURIComponent,toast:(...args)=>notices.push(args),
    api:async(url,options)=>{
      calls.push({url,options});
      if (!options) return {task:{state:running?'running':'done'},panel_config:{keep_background:false,llm_model:'old-api',proof_model:'old-api'}};
      return {llm_model:'subscription:gemini',proof_model:'subscription:gemini'};
    }});
  vm.runInContext(section('function bindSubscriptions(','function drawerBody('),ctx);
  ctx.bindSubscriptions();await use.onclick();
  return {state,calls,notices};
}

test('choosing a subscription updates this project and defaults without starting or translating anything',async()=>{
  const {state,calls} = await choose(false);
  assert.equal(calls.length,3);
  assert.match(calls[1].url,/\/clip\/panel$/);
  assert.equal(calls[1].options.json.config.keep_background,false);
  assert.equal(calls[1].options.json.config.llm_model,'subscription:gemini');
  assert.equal(calls[1].options.json.config.proof_model,'subscription:gemini');
  assert.equal(calls[2].url,'/api/settings');
  assert.equal(state.panelCfg.llm_model,'subscription:gemini');
  assert.ok(calls.every(call=>!call.url.includes('/runs')&&!call.url.includes('dub-languages')));
});

test('an active run prevents both project and default model changes',async()=>{
  const {calls,notices} = await choose(true);
  assert.equal(calls.length,1);
  assert.match(notices[0][0],/Wait for the current run/);
});

test('browser sign-in makes the model choice visible on the first status refresh',async()=>{
  const card = {innerHTML:''};
  const state = {draft:{subscriptions:{}},models:[],runOpts:{}};
  const ctx = vm.createContext({state, $:()=>card, bindSubscriptions(){},
    subscriptionConnections:()=>state.models.join(','),
    api:async url=>url==='/api/subscriptions'?{chatgpt:{connected:true}}:
      {models:['subscription:chatgpt/test-model'],labels:{}},toast(){}});
  vm.runInContext(section('async function refreshSubscriptions(','function bindSubscriptions('),ctx);
  await ctx.refreshSubscriptions();
  assert.equal(card.innerHTML,'subscription:chatgpt/test-model');
  assert.equal(state.runOpts,null);
});

test('connected Gemini refreshes a stale generic-only model list even without a status change',async()=>{
  const card={innerHTML:''}, status={gemini:{connected:true}};
  const state={draft:{subscriptions:status},models:['subscription:gemini'],runOpts:{}};
  const ctx=vm.createContext({state,$:()=>card,bindSubscriptions(){},
    subscriptionConnections:()=>state.models.join(','),toast(){},
    api:async url=>url==='/api/subscriptions'?status:{models:['subscription:gemini/gemini-current-high'],labels:{}}});
  vm.runInContext(section('async function refreshSubscriptions(','function bindSubscriptions('),ctx);
  await ctx.refreshSubscriptions();
  assert.equal(card.innerHTML,'subscription:gemini/gemini-current-high');
  assert.equal(state.runOpts,null);
  assert.equal(state.subscriptionRefreshing,false);
});
