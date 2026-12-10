(() => {
  'use strict';

  // Positive zero heights, rounded once to the nearest browser number.
  const heights = [14.134725141734695, 21.022039638771556, 25.01085758014569, 30.424876125859512];
  const names = ['t₁', 't₂', 't₃', 't₄'];
  const end = 32;
  const cutoff = 40;
  const logs = Array.from({length: cutoff + 1}, (_, n) => Math.log(n));
  // B_(2k)/(2k)! for the Euler–Maclaurin tail, NIST DLMF §25.2(iii).
  const corrections = [
    1/12, -1/720, 1/30240, -1/1209600, 1/47900160, -691/1307674368000,
    1/74724249600, -3617/10670622842880000, 43867/5109094217170944000
  ];

  function zetaAt(sigma, t) {
    // Sum up to N-1. Factor N^(-s) out of the integral and the correction terms.
    let real = 0, imag = 0;
    for (let n = 1; n < cutoff; n++) {
      const weight = Math.exp(-sigma * logs[n]);
      real += weight * Math.cos(t * logs[n]);
      imag -= weight * Math.sin(t * logs[n]);
    }
    const denom = (sigma-1)**2 + t*t;
    let tailRe = .5 + cutoff * (sigma-1) / denom;
    let tailIm = -cutoff * t / denom;
    let productRe = 1, productIm = 0;
    // At odd orders the product is s(s+1)…(s+j-1) / N^j.
    for (let j = 1; j < 2 * corrections.length; j++) {
      const factor = sigma + j - 1;
      const nextRe = (factor * productRe - t * productIm) / cutoff;
      productIm = (factor * productIm + t * productRe) / cutoff;
      productRe = nextRe;
      if (j % 2 === 1) {
        const coefficient = corrections[(j-1)/2];
        tailRe += coefficient * productRe;
        tailIm += coefficient * productIm;
      }
    }
    const amplitude = Math.exp(-sigma * logs[cutoff]);
    const cosine = amplitude * Math.cos(t * logs[cutoff]);
    const sine = amplitude * Math.sin(t * logs[cutoff]);
    return {real: real + cosine*tailRe + sine*tailIm, imag: imag + cosine*tailIm - sine*tailRe, t};
  }

  const panel = document.getElementById('zeta');
  const el = id => document.getElementById('zeta-' + id);
  const plot = el('plot');
  const slider = el('sigma');
  const times = Array.from({length: end * 40 + 1}, (_, i) => i / 40);
  times.push(...heights);
  times.sort((a, b) => a - b);
  const zeroIndices = heights.map(t => times.indexOf(t));
  let sigma = Number(slider.value);
  let selected = 0;
  let flat = false;
  let curve = [];
  let framingPoints;
  let pose = initialPose();
  let drag = null;
  let markers = [];
  let pending = false;
  let lastPoint;
  let detailResized = true;

  function surface(canvas) {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    const width = Math.round(w * ratio), height = Math.round(h * ratio);
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(width / w, 0, 0, height / h, 0, 0);
    ctx.clearRect(0, 0, w, h);
    ctx.lineCap = ctx.lineJoin = 'round';
    return {ctx, w, h};
  }

  function line(ctx, a, b, color, width = 1) {
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.lineTo(b.x, b.y);
    ctx.stroke();
  }

  function dot(ctx, p, radius, fill, stroke = '#fff', border = 1.5) {
    ctx.fillStyle = fill;
    ctx.strokeStyle = stroke;
    ctx.lineWidth = border;
    ctx.beginPath();
    ctx.arc(p.x, p.y, radius, 0, 2*Math.PI);
    ctx.fill();
    ctx.stroke();
  }

  function label(ctx, text, x, y, color = '#41555b', align = 'center') {
    ctx.textAlign = align;
    ctx.textBaseline = 'middle';
    ctx.font = '600 12px system-ui, sans-serif';
    ctx.strokeStyle = '#faf9f5';
    ctx.lineWidth = 4;
    ctx.strokeText(text, x, y);
    ctx.fillStyle = color;
    ctx.fillText(text, x, y);
  }

  function path(ctx, points, color, width) {
    ctx.beginPath();
    ctx.moveTo(points[0].x, points[0].y);
    for (let i = 1; i < points.length; i++) ctx.lineTo(points[i].x, points[i].y);
    ctx.lineWidth = width;
    ctx.strokeStyle = color;
    ctx.stroke();
  }

  function rotate(basis, yaw, pitch, roll = 0) {
    // Rotate all three orthonormal axes in screen space so each drag is relative
    // to the current view. Positive depth faces the viewer.
    return basis.map(([x, y, z]) => {
      const u = x*Math.cos(yaw) + z*Math.sin(yaw);
      const v = z*Math.cos(yaw) - x*Math.sin(yaw);
      const up = y*Math.cos(pitch) - v*Math.sin(pitch);
      return [u*Math.cos(roll) - up*Math.sin(roll), u*Math.sin(roll) + up*Math.cos(roll),
              y*Math.sin(pitch) + v*Math.cos(pitch)];
    });
  }

  function initialPose() {
    return rotate([[1,0,0], [0,1,0], [0,0,1]], 1.02, -.46, .025);
  }

  function shadeRibbon(ctx, run, depth, width) {
    const a = run[0], b = run[run.length-1];
    const span = Math.hypot(b.x-a.x, b.y-a.y);
    if (!span) return;
    const nx = (a.y-b.y)*width/(2*span), ny = (b.x-a.x)*width/(2*span);
    const mid = run[Math.floor(run.length/2)];
    const shade = ctx.createLinearGradient(mid.x-nx, mid.y-ny, mid.x+nx, mid.y+ny);
    const light = Math.round(35 + depth*3);
    shade.addColorStop(0, '#064c56');
    shade.addColorStop(.2, 'hsl(182, 62%, ' + light + '%)');
    shade.addColorStop(.48, 'hsl(177, 52%, ' + (light+12) + '%)');
    shade.addColorStop(.83, 'hsl(182, 62%, ' + light + '%)');
    shade.addColorStop(1, '#064c56');
    path(ctx, run, shade, width);
  }

  function drawSpace({ctx, w, h}) {
    const [re, im, axis] = pose;
    const project = ({real, imag, t}) => {
      const z = (t - end/2) * .29;
      return {x: real*re[0] + imag*im[0] + z*axis[0],
              y: -(real*re[1] + imag*im[1] + z*axis[1]),
              depth: real*re[2] + imag*im[2] + z*axis[2]};
    };
    const origin = t => project({real: 0, imag: 0, t});
    const points = curve.map(project);
    const realEnd = project({real: 1.3, imag: 0, t: 0});
    const imagEnd = project({real: 0, imag: 1.3, t: 0});
    const rodEnd = origin(end + 1.3);
    // Frame both ends of the slider so the axis stays still as the slice moves.
    if (!framingPoints) {
      const grid = times.filter((_, i) => i % 5 === 0);
      framingPoints = [.5, .6].flatMap(s => grid.map(t => zetaAt(s, t)));
    }
    const bounds = framingPoints.map(project).concat([origin(0), rodEnd, realEnd, imagEnd]);
    const xs = bounds.map(p => p.x), ys = bounds.map(p => p.y);
    const left = Math.min(...xs), right = Math.max(...xs);
    const top = Math.min(...ys), bottom = Math.max(...ys);
    const scale = Math.min((w - 85)/(right-left), (h - 122)/(bottom-top));
    const screen = p => ({x: w/2 + scale*(p.x - (left+right)/2),
                          y: h/2 + scale*(p.y - (top+bottom)/2), depth: p.depth});
    const at = t => screen(origin(t));
    const projected = points.map(screen);
    const base = at(0);
    for (const [text, tip] of [['Re ζ', realEnd], ['Im ζ', imagEnd]]) {
      const p = screen(tip);
      if (Math.hypot(p.x-base.x, p.y-base.y) < 26) continue;
      line(ctx, base, p, '#a6b4b1', 1.4);
      label(ctx, text, p.x, p.y + (p.y < base.y ? -12 : 12), '#637677');
    }
    const tip = screen(rodEnd);
    const projectedLength = Math.hypot(tip.x-base.x, tip.y-base.y);
    const dx = (tip.x-base.x)/(projectedLength || 1);
    const dy = (tip.y-base.y)/(projectedLength || 1);
    const parts = [];
    // Interleave short runs of the curve and the rod in back-to-front order.
    for (let t = 0; t < end + 1.3; t += .25) {
      const a = at(t), b = at(Math.min(t + .25, end + 1.3));
      parts.push({depth: (a.depth+b.depth)/2, a, b});
    }
    for (let i = 0; i < projected.length-1; i += 6) {
      const run = projected.slice(i, i+7);
      parts.push({depth: run[Math.floor(run.length/2)].depth, run});
    }
    const stroke = Math.min(12, Math.max(4.5, scale*.13));
    for (const part of parts.sort((a, b) => a.depth - b.depth)) {
      if (!part.run) {
        line(ctx, part.a, part.b, '#334750', 2.6);
        continue;
      }
      shadeRibbon(ctx, part.run, part.depth, stroke);
    }
    if (projectedLength > 90) {
      for (let t = 0; t <= end; t += 4) {
        const p = at(t);
        line(ctx, {x:p.x-3*dy, y:p.y+3*dx}, {x:p.x+3*dy, y:p.y-3*dx}, '#334750', 1.4);
      }
      line(ctx, tip, {x:tip.x-9*dx-4*dy, y:tip.y-9*dy+4*dx}, '#334750', 2.5);
      line(ctx, tip, {x:tip.x-9*dx+4*dy, y:tip.y-9*dy-4*dx}, '#334750', 2.5);
      label(ctx, 't', tip.x+13*dx, tip.y+13*dy);
    }
    const start = projected[0];
    dot(ctx, start, 3.7, '#096965');
    label(ctx, 't = 0', start.x, start.y-16);
    markers = zeroIndices.map(i => projected[i]);
    markers.forEach((p, i) => {
      const foot = at(heights[i]);
      if (sigma > .5) {
        line(ctx, foot, p, '#c45329', 2);
        dot(ctx, foot, 3.5, '#fff', '#334750');
      }
      if (i !== selected) dot(ctx, p, 4.6, '#db7049');
      if (projectedLength > 210 || i === selected) {
        const offset = i % 2 ? -20 : 20;
        label(ctx, names[i], p.x - dy*offset, p.y + dx*offset, '#9c431f');
      }
    });
    highlight(ctx, markers[selected]);
  }

  function highlight(ctx, p) {
    dot(ctx, p, 11, 'rgba(221,99,48,.15)', 'rgba(190,73,23,.36)', 1);
    dot(ctx, p, 6.6, '#dd5724', '#fff', 2);
  }

  function drawPlane({ctx, w, h}) {
    const scale = Math.min((w-45)/4.9, (h-110)/3.8);
    const x = real => w/2 + (real-.66)*scale;
    const y = imag => h/2 - imag*scale;
    const point = p => ({x:x(p.real), y:y(p.imag)});
    const left = 22, right = w-22, top = 50, bottom = h-46;
    for (let n = Math.ceil((left-x(0))/scale); x(n) <= right; n++) {
      line(ctx, {x:x(n),y:top}, {x:x(n),y:bottom}, n ? '#dfe4df' : '#788b8b', n ? 1 : 1.4);
      if (n && x(n) < right-34) label(ctx, String(n), x(n), y(0)+15);
    }
    for (let n = -1; n <= 1; n++) {
      line(ctx, {x:left,y:y(n)}, {x:right,y:y(n)}, n ? '#dfe4df' : '#788b8b', n ? 1 : 1.4);
      if (n) label(ctx, String(n), x(0)-13, y(n));
    }
    label(ctx, 'Re ζ', right, y(0)+15, '#425b60', 'right');
    label(ctx, 'Im ζ', x(0), top-5);
    const projected = curve.map(point);
    path(ctx, projected, '#086c70', 3.2);
    dot(ctx, projected[0], 3.8, '#096965');
    label(ctx, 't = 0', projected[0].x, projected[0].y-15);
    markers = zeroIndices.map(i => projected[i]);
    dot(ctx, {x:x(0), y:y(0)}, 4.2, '#334750');
    if (sigma > .5) markers.forEach(p => dot(ctx, p, 3, '#dd7449', '#fff', 1));
    highlight(ctx, markers[selected]);
  }

  function drawDetail({ctx, w, h}, point, distance) {
    // Look along t. Re-evaluate just the selected arc to preserve the shape on zoom.
    const radius = .026 + 1.08 * distance;
    const scale = Math.min(w, h) / (2*radius);
    const center = {x:w*.39, y:h*.5};
    const map = p => ({x:center.x + scale*p.real, y:center.y - scale*p.imag});
    const samples = [];
    for (let i = -56; i <= 56; i++) {
      samples.push(map(zetaAt(sigma, point.t + i*radius/16)));
    }
    const marked = map(point);
    line(ctx, {x:0, y:center.y}, {x:w,y:center.y}, '#b1bfbd');
    line(ctx, {x:center.x,y:0}, {x:center.x,y:h}, '#b1bfbd');
    path(ctx, samples, '#0b7573', 3.2);
    ctx.setLineDash([3,3]);
    line(ctx, center, marked, '#b34620', 2);
    ctx.setLineDash([]);
    dot(ctx, center, 4.4, '#334750');
    highlight(ctx, marked);
    label(ctx, '0', center.x-13, center.y+14);
    const unit = radius < .055 ? .01 : radius < .11 ? .02 : .05;
    line(ctx, {x:10,y:h-12}, {x:10+unit*scale,y:h-12}, '#596e70', 2);
    label(ctx, String(unit), 16+unit*scale, h-12, '#596e70', 'left');
  }

  function render() {
    pending = false;
    if (!panel.classList.contains('active') || !plot.clientWidth) return;
    if (!curve.length) curve = times.map(t => zetaAt(sigma, t));
    const point = curve[zeroIndices[selected]];
    const distance = Math.hypot(point.real, point.imag);
    if (flat) drawPlane(surface(plot));
    else drawSpace(surface(plot));
    if (lastPoint !== point) updateReadout(distance);
    if (lastPoint !== point || detailResized) {
      drawDetail(surface(el('detail')), point, distance);
      lastPoint = point;
      detailResized = false;
    }
  }

  function updateReadout(distance) {
    el('point-key').textContent = 'At ' + names[selected];
    el('distance-label').textContent = 'Distance to axis at ' + names[selected];
    el('distance').textContent = distance.toFixed(6);
    el('explanation').textContent = sigma === .5
      ? 'The curve crosses the axis here. Move σ toward 0.60 to open a gap.'
      : 'The curve misses the axis at this height. The dashed line shows the gap.';
  }

  function schedule() {
    if (!pending) requestAnimationFrame(render);
    pending = true;
  }

  function setSlice(value) {
    slider.value = value;
    sigma = Number(slider.value);
    el('sigma-value').textContent = 'σ = ' + sigma.toFixed(3);
    panel.querySelectorAll('[data-sigma]').forEach(button => {
      button.setAttribute('aria-pressed', Number(button.dataset.sigma) === sigma);
    });
    curve = [];
    schedule();
  }

  function setView(isFlat) {
    flat = isFlat;
    plot.classList.toggle('flat', flat);
    el('3d').setAttribute('aria-pressed', !flat);
    el('2d').setAttribute('aria-pressed', flat);
    el('reset').disabled = flat;
    el('axis-key').textContent = flat ? 'Origin' : 'Zero axis';
    el('hint').textContent = flat ? 'Looking along the zero axis' : 'Drag or use arrow keys to rotate';
    plot.setAttribute('aria-label', flat ? 'Zeta curve in the complex plane' : 'Rotatable 3D zeta curve');
    schedule();
  }

  heights.forEach((t, i) => {
    const label = document.createElement('label');
    const input = document.createElement('input');
    input.type = 'radio';
    input.name = 'zeta-height';
    input.value = i;
    input.checked = selected === i;
    input.addEventListener('change', () => { selected = i; schedule(); });
    const text = document.createElement('span');
    text.textContent = names[i] + ' ≈ ' + t.toFixed(3);
    label.append(input, text);
    el('heights').append(label);
  });
  slider.addEventListener('input', () => setSlice(slider.value));
  panel.querySelectorAll('[data-sigma]').forEach(button => {
    button.addEventListener('click', () => setSlice(button.dataset.sigma));
  });
  el('2d').addEventListener('click', () => setView(true));
  el('3d').addEventListener('click', () => setView(false));
  el('reset').addEventListener('click', () => { pose = initialPose(); schedule(); });
  plot.addEventListener('pointerdown', event => {
    if (flat || !event.isPrimary || event.button !== 0) return;
    drag = {x:event.clientX, y:event.clientY, id:event.pointerId, pose};
    plot.setPointerCapture(event.pointerId);
  });
  plot.addEventListener('pointermove', event => {
    if (!drag || event.pointerId !== drag.id) return;
    const dx = event.clientX - drag.x, dy = event.clientY - drag.y;
    pose = rotate(drag.pose, dx * .009, dy * .009);
    schedule();
  });
  plot.addEventListener('pointerup', event => {
    if (!drag || event.pointerId !== drag.id) return;
    if (Math.hypot(event.clientX-drag.x, event.clientY-drag.y) < 5) {
      const rect = plot.getBoundingClientRect();
      const i = markers.findIndex(p => Math.hypot(p.x+rect.left-event.clientX, p.y+rect.top-event.clientY) <= 13);
      if (i >= 0) el('heights').querySelectorAll('input')[i].click();
    }
    drag = null;
  });
  plot.addEventListener('lostpointercapture', () => { drag = null; });
  plot.addEventListener('keydown', event => {
    const angles = {ArrowLeft:[-.12,0], ArrowRight:[.12,0], ArrowUp:[0,-.12], ArrowDown:[0,.12]};
    if (flat || !angles[event.key]) return;
    event.preventDefault();
    pose = rotate(pose, ...angles[event.key]);
    schedule();
  });
  document.addEventListener('companion-tab', e => { if (e.detail === 'zeta') schedule(); });
  const resize = new ResizeObserver(() => {
    detailResized = true;
    schedule();
  });
  resize.observe(plot);
  resize.observe(el('detail'));
  setView(false);
  setSlice(slider.value);
})();
