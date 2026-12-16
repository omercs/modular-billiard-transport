// Optional offline smoke test using only Node's standard library.
const fs=require('node:fs'), vm=require('node:vm'), assert=require('node:assert/strict');
const html=fs.readFileSync('results_astronaut/flight.html','utf8');
const elements={};
for(const match of html.matchAll(/ id="([^"]+)"/g)) elements[match[1]]={style:{},value:'0'};
let frame;
const context={document:{getElementById:id=>elements[id]},performance:{now:()=>0},
  requestAnimationFrame:cb=>{frame=cb;return 1},cancelAnimationFrame:()=>{frame=null}};
vm.runInNewContext(html.split('<script>')[1].split('</script>')[0],context);
const e=elements;
for(const [m,time,volume] of [['0','0.3313','31.6%'],['1','0.2857','49.3%']]){
  e.which.value=m; e.which.onchange(); e.finish.onclick();
  assert.ok(e.vol.textContent.includes(volume));
  e.reset.onclick();assert.ok(e.clock.innerHTML.includes('0.0000'));
  e.photon.onclick();assert.ok(e.freq.innerHTML.includes('80.00%'));
  e.horizon.onclick();assert.ok(e.clock.innerHTML.includes(time));
  e.play.onclick();frame(1000);e.play.onclick();assert.equal(frame,null);
  for(let i=0;i<=100;i++){
    e.slider.value=i*10000;e.slider.oninput();
    assert.ok(!/NaN|undefined/.test(e.group.innerHTML+e.measures.innerHTML));
    assert.equal(e.group.innerHTML.match(/<circle/g).length,7);
  }
  e.finish.onclick();e.play.onclick();frame(16001);assert.equal(frame,null);
  e.horizon.onclick();e.which.value=m==='0'?'1':'0';e.which.onchange();
  assert.equal(e.astroInfo.textContent,'z = 1.000');
}
console.log('Both flight views, controls, 202 slider positions and depth-preserving model changes passed.');
