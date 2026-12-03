'use strict';
// Usage: node docs/主题-20261030/compare-dom-snapshots.cjs original.json theme.json [more.json...]
// Pure comparison, no browser interaction and no implicit evidence writes.
const fs=require('node:fs');
const files=process.argv.slice(2);
if(files.length<2){console.error('Usage: compare-dom-snapshots.cjs baseline.json comparison.json [more.json...]');process.exit(2);}
const read=file=>JSON.parse(fs.readFileSync(file,'utf8'));
const base=read(files[0]);
const results=[];
for(const file of files.slice(1)){
  const next=read(file),differences=[];
  const equal=(key,a,b)=>{if(JSON.stringify(a)!==JSON.stringify(b))differences.push({key,baseline:a,actual:b});};
  equal('viewport',base.viewport,next.viewport);
  equal('element keys',base.elements.map(x=>x.key),next.elements.map(x=>x.key));
  const map=new Map(next.elements.map(element=>[element.key,element]));
  for(const before of base.elements){
    const after=map.get(before.key);if(!after)continue;
    if(before.rect.some((number,index)=>Math.abs(number-after.rect[index])>.5))differences.push({key:before.key+'.rect',baseline:before.rect,actual:after.rect});
    for(const field of ['nodeId','port','scroll','geometry'])equal(before.key+'.'+field,before[field],after[field]);
  }
  equal('edgePaths',base.edgePaths,next.edgePaths);
  equal('dataPixels',base.dataPixels,next.dataPixels);
  equal('controls',base.controls,next.controls);
  results.push({baseline:files[0],comparison:file,themes:[base.theme,next.theme],pass:differences.length===0,differences});
}
console.log(JSON.stringify({pass:results.every(result=>result.pass),pixelTolerance:.5,results},null,2));
if(results.some(result=>!result.pass))process.exitCode=1;
