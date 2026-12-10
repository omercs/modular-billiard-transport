(() => {
  'use strict';
  const el = id => document.getElementById('chaos-' + id);
  const panel = document.getElementById('chaos');
  const canvas = el('canvas');
  const ctx = canvas.getContext('2d');
  const walls = ['x = 0', 'x = ½', 'unit circle'];
  const textures = new Map();
  const coefficients = {2: 'a₂', 3: 'a₃', 5: 'a₅'};
  let prime = el('primes').querySelector(':checked').value;
  let ray = chaosData.rays[1];
  let time = ray.segments[3].t;
  let mode = chaosData.modes[7];
  let frame = null;
  let lastTick = null;

  function position(s, distance) {
    const sh = Math.sinh(distance);
    const d = Math.cosh(distance) - s.v * sh;
    return {x:s.x + s.y*s.u*sh/d, y:s.y/d};
  }

  function bounceCount() {
    const i = ray.segments.findIndex(s => time < s.t + s.length - 1e-12);
    return i === -1 ? ray.segments.length : i;
  }

  function commonRounded(pair) {
    for (let digits = 9; digits >= 0; digits--) {
      const a = Number(pair[0]).toFixed(digits);
      if (a === Number(pair[1]).toFixed(digits)) return a;
    }
    return '';
  }

  function texture() {
    if (!textures.has(mode.number)) {
      const img = new Image();
      img.onload = draw;
      img.onerror = draw;
      textures.set(mode.number, img);
      img.src = 'chaos/wave-' + mode.number + '.png';
    }
    return textures.get(mode.number);
  }

  function draw() {
    if (!panel.classList.contains('active') || !ctx) return;
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    const width = Math.round(w*ratio), height = Math.round(h*ratio);
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    ctx.setTransform(width/w,0,0,height/h,0,0);
    ctx.clearRect(0,0,w,h);
    const left = 43, right = w-16, top = 26, bottom = h-38;
    const px = y => left + (right-left)*Math.log(y/chaosData.yMin)/Math.log(chaosData.yMax/chaosData.yMin);
    const py = x => bottom - (bottom-top)*x*2;
    const perimeter = new Path2D();
    perimeter.moveTo(right,top);
    for (let k=0; k<=64; k++) {
      const x = .5*(1-k/64);
      perimeter.lineTo(px(Math.sqrt(1-x*x)),py(x));
    }
    perimeter.lineTo(right,bottom);
    ctx.save();
    ctx.clip(perimeter);
    ctx.fillStyle = '#111f30';
    ctx.fillRect(left,top,right-left,bottom-top);
    const img = texture();
    if (img.complete && img.naturalWidth) ctx.drawImage(img,left,top,right-left,bottom-top);
    ctx.strokeStyle = 'rgba(220,239,255,.13)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (const y of [1,1.5,2,3,4]) {
      ctx.moveTo(px(y),top); ctx.lineTo(px(y),bottom);
    }
    ctx.moveTo(left,py(.25)); ctx.lineTo(right,py(.25));
    ctx.stroke();
    ctx.restore();
    ctx.strokeStyle = '#95a9b7';
    ctx.lineWidth = 1.25;
    ctx.stroke(perimeter); // open on the cusp side

    ctx.fillStyle = '#b7cad8';
    ctx.font = '11px ui-monospace, monospace';
    ctx.textAlign = 'center';
    for (const y of [1,1.5,2,3,4]) ctx.fillText(String(y),px(y),bottom+15);
    ctx.fillText('height y  (log scale)',(left+right)/2,h-5);
    ctx.textAlign = 'right';
    for (const x of [0,.25,.5]) ctx.fillText(String(x),left-7,py(x)+3);
    ctx.fillText('open cusp →',right,top-10);
    ctx.textAlign = 'left';
    ctx.fillText('x',left-13,top-10);

    const count = bounceCount();
    const current = Math.min(count, ray.segments.length-1);
    const first = Math.max(0,current-5);
    let head;
    for (let i=first; i<=current; i++) {
      const s = ray.segments[i];
      const distance = Math.max(0,Math.min(time-s.t,s.length));
      const steps = Math.max(1,Math.ceil(distance/.012));
      ctx.beginPath();
      ctx.moveTo(px(s.y),py(s.x));
      for (let k=1; k<=steps; k++) {
        head = position(s,distance*k/steps);
        ctx.lineTo(px(head.y),py(head.x));
      }
      ctx.lineWidth = i === current ? 2.8 : 2;
      ctx.strokeStyle = 'rgba(255,193,103,' + (1-.14*(current-i)) + ')';
      ctx.stroke();
      if (i > 0) {
        ctx.fillStyle = '#ffc574';
        ctx.beginPath(); ctx.arc(px(s.y),py(s.x),2.4,0,2*Math.PI); ctx.fill();
      }
    }
    ctx.fillStyle = '#ffcd78';
    ctx.strokeStyle = '#362014';
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(px(head.y),py(head.x),5.3,0,2*Math.PI); ctx.fill(); ctx.stroke();
    if (!img.complete || !img.naturalWidth) {
      ctx.fillStyle='#fff'; ctx.fillText(img.complete ? 'Wave image unavailable' : 'Loading wave…',left+10,top+19);
    }
    const lastWall = count ? ' · ' + walls[ray.segments[count-1].wall] : '';
    el('ray-state').textContent = 'Bounces ' + count + ' / ' + ray.segments.length + lastWall;
    el('coordinate').textContent = 'x ' + head.x.toFixed(3) + '   y ' + head.y.toFixed(3);
    el('time').value = Math.round(1000*time/ray.duration);
    el('time').setAttribute('aria-valuetext', count + ' of 24 bounces, distance ' + time.toFixed(2));
    el('next').disabled = count === ray.segments.length;
  }

  function signOf([lo, hi]) {
    if (Number(lo) > 0) return 'Positive';
    if (Number(hi) < 0) return 'Negative';
    return 'Unresolved';
  }

  function showHeckeValue() {
    const bounds = mode.hecke[prime];
    const sign = signOf(bounds);
    const prefix = sign === 'Positive' ? '+' : '';
    el('sign').textContent = sign;
    el('sign').dataset.sign = sign;
    el('hecke').textContent = coefficients[prime] + ' ≈ ' + prefix + commonRounded(bounds);
    el('lo').textContent = bounds[0];
    el('hi').textContent = bounds[1];
  }

  function selectPrime(p) {
    prime = p;
    el('coefficient').textContent = coefficients[prime];
    const symbols = {Positive: '+', Negative: '−', Unresolved: '?'};
    for (const m of chaosData.modes) {
      const sign = signOf(m.hecke[prime]);
      const input = el('modes').querySelector('input[value="' + m.number + '"]');
      input.setAttribute('aria-label', 'Mode ' + m.number + ', ' + sign.toLowerCase() + ' for prime ' + prime);
      const marker = input.parentElement.querySelector('b');
      marker.textContent = symbols[sign];
      marker.dataset.sign = sign;
    }
    showHeckeValue();
  }

  function selectMode(m) {
    mode = m;
    el('mode-title').textContent = 'Mode ' + m.number;
    el('level').textContent = 'λ ≈ ' + commonRounded(m.level);
    showHeckeValue();
    draw();
  }

  function pause() {
    if (frame !== null) cancelAnimationFrame(frame);
    frame = null;
    lastTick = null;
    el('play').textContent = time >= ray.duration ? 'Replay ray' : 'Play ray';
    el('play').setAttribute('aria-pressed','false');
  }

  function tick(stamp) {
    if (lastTick !== null) time = Math.min(ray.duration,time+.38*Math.min((stamp-lastTick)/1000,.1));
    lastTick = stamp;
    draw();
    if (time >= ray.duration) pause();
    else frame = requestAnimationFrame(tick);
  }

  for (const m of chaosData.modes) {
    const label = document.createElement('label');
    const input = document.createElement('input');
    input.type = 'radio'; input.name = 'chaos-mode'; input.value = m.number;
    input.checked = m.number === mode.number;
    input.addEventListener('change', () => selectMode(m));
    const number = document.createElement('span');
    number.append(String(m.number), document.createElement('b'));
    label.append(input,number);
    el('modes').append(label);
  }
  el('primes').addEventListener('change', event => selectPrime(event.target.value));
  chaosData.rays.forEach((r,i) => el('launch').add(new Option(r.name,String(i))));
  el('launch').value = String(chaosData.rays.indexOf(ray));
  el('launch').addEventListener('change', () => {
    ray = chaosData.rays[Number(el('launch').value)]; time = 0; pause(); draw();
  });
  el('play').addEventListener('click', () => {
    if (frame !== null) { pause(); return; }
    if (time >= ray.duration) time = 0;
    el('play').textContent = 'Pause ray';
    el('play').setAttribute('aria-pressed','true');
    frame = requestAnimationFrame(tick);
  });
  el('next').addEventListener('click', () => {
    const next = ray.segments[bounceCount()];
    if (next) time = next.t+next.length;
    pause(); draw();
  });
  el('reset').addEventListener('click', () => { time=0; pause(); draw(); });
  el('time').addEventListener('input', () => {
    time = Number(el('time').value)/1000*ray.duration; pause(); draw();
  });
  document.addEventListener('companion-tab', e => { if (e.detail === 'chaos') draw(); else pause(); });
  document.addEventListener('visibilitychange', () => { if (document.hidden) pause(); });
  new ResizeObserver(draw).observe(canvas);
  pause();
  selectPrime(prime);
  selectMode(mode);
})();
