/* Dependency-free DOM-contract tests. These do not replace a real browser check. */
'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const root = path.resolve(__dirname, '../..');
const html = fs.readFileSync(path.join(__dirname, 'gnn.html'), 'utf8');
const match = html.match(/<script[^>]*id="wave-replay-data"[^>]*>([\s\S]*?)<\/script>/);
assert.ok(match, 'The generated report must contain the replay payload');
const payload = JSON.parse(match[1]);
const ids = ['wave-stage','wave-mode','wave-origin','wave-model','wave-horizon','wave-hour',
  'wave-speed','wave-truth','wave-play','wave-reset','wave-readout','wave-note','wave-demo','wave-svg','wave-png'];
const elements = {};
function element(id) {
  return {id, value:'', textContent:'', innerHTML:'', checked:true, min:'0', max:'168', events:{}, attrs:{},
    addEventListener(name, callback) {this.events[name]=callback;},
    fire(name) {assert.ok(this.events[name], `${id} has a ${name} handler`);this.events[name]();},
    setAttribute(name,value) {this.attrs[name]=value;}};
}
ids.forEach(id=>{assert.ok(html.includes(`id="${id}"`));elements[id]=element(id);});
const defaults = {'wave-mode':'replay','wave-origin':'96','wave-model':'Momentum GNN',
  'wave-horizon':'12','wave-hour':'60','wave-speed':'2'};
Object.entries(defaults).forEach(([id,value])=>elements[id].value=value);
const labels = Array.from({length:4},()=>({hidden:true}));
const player = {querySelector(selector){return elements[selector.slice(1)];},querySelectorAll(){return labels;}};
let interval=null, intervalId=0;
const blobs=new Map(), downloads=[];
let canvas=null;
const document={
  getElementById(id){return id==='wave-replay'?player:id==='wave-replay-data'?{textContent:match[1]}:elements[id];},
  body:{appendChild(){}},
  createElement(tag){
    if(tag==='a') return {remove(){},click(){downloads.push({name:this.download,blob:blobs.get(this.href)});}};
    if(tag==='canvas') {
      canvas={width:0,height:0,getContext(){return {drawImage(){}};},toBlob(callback,type){callback(new Blob(['canvas stub'],{type}));}};
      return canvas;
    }
    throw Error(`Unexpected element: ${tag}`);
  }
};
const context={document,Blob,console,
  URL:{createObjectURL(blob){const key=`blob:test-${blobs.size}`;blobs.set(key,blob);return key;},revokeObjectURL(){}},
  Image:class {set src(value){this.onload();}},
  XMLSerializer:class {serializeToString(svg){return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 650">${svg.innerHTML}</svg>`;}},
  setInterval(callback){interval=callback;return ++intervalId;},clearInterval(){interval=null;},setTimeout(callback){callback();}
};
vm.runInNewContext(fs.readFileSync(path.join(__dirname,'replay.js'),'utf8'),context);
const e=id=>elements['wave-'+id];
const valid=()=>assert.ok(!/NaN|undefined|Infinity/.test(e('stage').innerHTML),'SVG geometry must be finite');
valid();assert.match(e('readout').textContent,/Hour 60/);
e('play').fire('click');assert.ok(interval);interval();assert.match(e('readout').textContent,/Hour 61/);
e('play').fire('click');assert.equal(interval,null);
e('demo').fire('click');assert.equal(e('mode').value,'forecast');assert.match(e('note').textContent,/strictly before hour 96/);
let states=0;
for(const origin of Object.keys(payload.forecasts)) {
  e('origin').value=origin;e('origin').fire('change');
  for(const horizon of ['6','12','24']) {
    e('horizon').value=horizon;e('horizon').fire('change');
    assert.equal(Number(e('hour').max),Number(origin)+Number(horizon));
    for(const name of Object.keys(payload.forecasts[origin])) {
      e('model').value=name;e('model').fire('change');
      for(const reveal of [true,false]) {
        e('truth').checked=reveal;e('truth').fire('change');
        e('hour').value=e('hour').max;e('hour').fire('input');valid();states++;
        if(!reveal) assert.match(e('stage').innerHTML,/Observed cumulative: hidden/);
        if(name==='IC'||name==='LT') assert.match(e('stage').innerHTML,/Aggregate forecast only/);
      }
    }
  }
}
e('model').value='Momentum GNN';e('origin').value='96';e('horizon').value='12';e('truth').checked=true;
e('origin').fire('change');e('hour').value='102';e('hour').fire('input');
e('svg').fire('click');assert.equal(downloads[0].blob.type,'image/svg+xml');assert.match(downloads[0].name,/h102.svg$/);
e('png').fire('click');assert.equal(downloads[1].blob.type,'image/png');assert.equal(canvas.width,2200);assert.equal(canvas.height,1300);
e('hour').value=e('hour').max;e('play').fire('click');assert.equal(e('hour').value,e('hour').min);e('reset').fire('click');assert.equal(interval,null);
e('mode').value='replay';e('mode').fire('change');assert.equal(Number(e('hour').max),168);
for(const hour of [0,24,72,79,84,96,168]) {e('hour').value=String(hour);e('hour').fire('input');valid();}
fs.mkdirSync(path.join(root,'.cache'),{recursive:true});
downloads[0].blob.text().then(svg=>{
  fs.writeFileSync(path.join(root,'.cache/replay-test-frame.svg'),svg);
  console.log(`Replay DOM contract passed: ${states} forecast states, event replay, playback/reset, SVG export, PNG handler dimensions.`);
  console.log('PNG rendering and browser layout still require a real browser; the canvas here is a stub.');
});
