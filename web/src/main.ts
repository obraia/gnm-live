import './style.css';
import { Renderer, type MeshGroup, type MeshMode } from './renderer';

// ---------------------------------------------------------------------------------------------------------------
// Server types
interface ServerConfig {
  presets: Record<string, { label: string; landmarks: string; gmr: string; fit_steps: number }>;
  landmark_options: string[];
  gmr_options: string[];
  step_choices: number[];
  openxr_names: string[];
  num_vertices: number;
  num_triangles: number;
  mesh_groups: MeshGroup[];
}
interface SessionState {
  type: 'config'; preset: string; landmarks: string; gmr: string; fit_steps: number;
  fit_steps_override: number | null; fov_deg: number;
}
interface FrameHeader {
  id: number; ok: boolean; w: number; h: number; K?: number[][]; t?: number[]; rotations?: number[][];
  openxr?: number[]; timings: Record<string, number>; info: Record<string, unknown>;
  decode_ms: number; server_ms: number; dropped: number; jpeg_kb: number;
}
interface Pending { bitmap: ImageBitmap; sentAt: number; w: number; h: number; mediaTime: number }
interface Sample { id: number; name: string }
type Source = 'camera' | 'file' | 'sample';
type Facing = 'user' | 'environment';

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const MAX_IN_FLIGHT = 2;
const NUM_LANDMARKS = 729;
const MOBILE = '(max-width: 900px)';

const PRESET_TEXT: Record<string, string> = {
  light: 'Fastest. Great for phones and live demos.',
  balanced: 'Large landmark model in half precision.',
  quality: 'Full precision. Best accuracy, lower frame rate.',
};

// ---------------------------------------------------------------------------------------------------------------
// State
let config: ServerConfig;
let session: SessionState | null = null;
let renderer: Renderer;
let ws: WebSocket | null = null;
let running = false;
let starting = false;
let source: Source = 'camera';
let facing: Facing = 'user';
let stream: MediaStream | null = null;
let fileUrl: string | null = null;
let nextId = 1;
const pending = new Map<number, Pending>();
let lastShown: ImageBitmap | null = null;
let grabbing = false;
let lastMediaTime = -1;
// Files and samples: only send frames the decoder actually presented (a 10 fps clip must not be sent at 60 fps).
const hasFrameCallback = 'requestVideoFrameCallback' in HTMLVideoElement.prototype;
let freshFrame = false;
let freshMediaTime = 0;
let watching = false;
function watchFrames() {
  if (!hasFrameCallback || watching) return;
  watching = true;
  const next = () => video.requestVideoFrameCallback((_now, meta) => {
    freshFrame = true;
    freshMediaTime = meta.mediaTime;
    next();
  });
  next();
}
let frameSize = { w: 0, h: 0 };
let split = 0.5;

const video = document.createElement('video');
video.muted = true;
video.playsInline = true;
video.setAttribute('playsinline', '');
const grabCanvas = document.createElement('canvas');
const grabCtx = grabCanvas.getContext('2d')!;

const stats = { fps: 0, lastAt: 0, latency: 0 };

let recorder: MediaRecorder | null = null;
let recChunks: Blob[] = [];
let recStart = 0;
let recLastMedia = -1;
let recMediaOffset = 0;
/** Media time that keeps increasing when a file or sample loops during a recording. */
function recMediaClock(t: number): number {
  if (recLastMedia >= 0 && t + 0.5 < recLastMedia) recMediaOffset += Number.isFinite(video.duration) ? video.duration : recLastMedia;
  recLastMedia = t;
  return recMediaOffset + t;
}
let recTimer = 0;
let recFrames: { t: number; id: number; ok: boolean; openxr: number[] | null; rotations: number[][] | null; translation: number[] | null }[] = [];

// ---------------------------------------------------------------------------------------------------------------
// Startup
async function init() {
  setStatus('busy', 'Loading…');
  const [cfg, topo, edges, aoMask] = await Promise.all([
    fetch('/api/config').then((r) => r.json() as Promise<ServerConfig>),
    fetch('/api/topology?v=4').then((r) => r.arrayBuffer()),
    fetch('/api/edges?v=1').then((r) => r.arrayBuffer()),
    fetch('/api/aomask?v=1').then((r) => (r.ok ? r.arrayBuffer() : null)).catch(() => null),
  ]);
  config = cfg;
  renderer = new Renderer($('view'), new Uint32Array(topo), cfg.num_vertices, cfg.mesh_groups ?? [], new Uint32Array(edges),
    aoMask ? new Uint8Array(aoMask) : null, NUM_LANDMARKS);
  renderer.mirror = true;
  buildControls();
  buildBars();
  connect();
  fetch('/api/samples').then((r) => r.json()).then((list: Sample[]) => {
    $<HTMLSelectElement>('sample').innerHTML = list
      .map((s, i) => `<option value="${s.id}">Clip ${i + 1} — ${s.name.split('/')[0].replace('_', ' ')}</option>`).join('');
  }).catch(() => {});
  new ResizeObserver(relayout).observe($('stage'));
  window.addEventListener('resize', relayout);
  // debugging hooks: freeze the last frame and redraw it
  const w = window as unknown as { __redraw: () => void };
  w.__redraw = () => renderer.redraw();
  requestAnimationFrame(tick);
}

// ---------------------------------------------------------------------------------------------------------------
// Connection
function connect() {
  ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws`);
  ws.binaryType = 'arraybuffer';
  setStatus('busy', 'Connecting…');
  ws.onopen = () => {
    setStatus('on', 'Connected');
    pending.clear();
    sendConfig();
  };
  ws.onclose = () => {
    setStatus('off', 'Reconnecting…');
    for (const p of pending.values()) p.bitmap.close();
    pending.clear();
    setTimeout(connect, 1500);
  };
  ws.onmessage = (ev) => {
    if (typeof ev.data === 'string') {
      const m = JSON.parse(ev.data);
      if (m.type === 'config') applySession(m as SessionState);
      return;
    }
    onFrame(ev.data as ArrayBuffer);
  };
}

function sendJson(obj: object) {
  if (ws?.readyState === WebSocket.OPEN) ws.send(JSON.stringify(obj));
}

let selectedPreset = 'light';
function sendConfig() {
  const steps = $<HTMLSelectElement>('steps').value;
  sendJson({
    type: 'config',
    preset: selectedPreset,
    fit_steps: steps === '' ? null : Number(steps),
    fov_deg: Number($<HTMLInputElement>('fov').value),
    landmarks: $<HTMLSelectElement>('lm-model').value || null,
    gmr: $<HTMLSelectElement>('gmr-model').value || null,
  });
}

function applySession(s: SessionState) {
  session = s;
  selectedPreset = s.preset;
  for (const c of $('preset-cards').querySelectorAll<HTMLElement>('.card')) {
    c.classList.toggle('on', c.dataset.preset === s.preset);
    c.classList.remove('loading');
  }
  const stepSel = $<HTMLSelectElement>('steps');
  stepSel.options[0].text = `Preset default (${config.presets[s.preset]?.fit_steps ?? '?'})`;
  if (s.fit_steps_override === null) stepSel.value = '';
  $<HTMLInputElement>('fov').value = String(s.fov_deg);
  $('fov-out').textContent = `${Math.round(s.fov_deg)}°`;
  if ($('status').dataset.state === 'busy' && ws?.readyState === WebSocket.OPEN) setStatus('on', 'Connected');
}

// ---------------------------------------------------------------------------------------------------------------
// Capture
function tick() {
  requestAnimationFrame(tick);
  if (!running || ws?.readyState !== WebSocket.OPEN || grabbing) return;
  if (video.readyState < 2 || !video.videoWidth) return;
  if (pending.size >= MAX_IN_FLIGHT) {
    // the server only processes the newest frame: drop requests that never got an answer
    const now = performance.now();
    for (const [id, p] of pending) if (now - p.sentAt > 3000) { p.bitmap.close(); pending.delete(id); }
    if (pending.size >= MAX_IN_FLIGHT) return;
  }
  if (source !== 'camera') {
    if (hasFrameCallback) {
      if (!freshFrame) return;
      freshFrame = false;
    } else {
      if (video.currentTime === lastMediaTime) return;
      lastMediaTime = video.currentTime;
    }
  }
  void grabAndSend();
}

async function grabAndSend() {
  grabbing = true;
  try {
    const max = Number($<HTMLSelectElement>('send-size').value);
    const vw = video.videoWidth, vh = video.videoHeight;
    const s = Math.min(1, max / Math.max(vw, vh));
    const w = Math.round((vw * s) / 2) * 2, h = Math.round((vh * s) / 2) * 2;
    if (grabCanvas.width !== w || grabCanvas.height !== h) { grabCanvas.width = w; grabCanvas.height = h; }
    grabCtx.drawImage(video, 0, 0, w, h);
    const mediaTime = hasFrameCallback && source !== 'camera' ? freshMediaTime : video.currentTime;
    const [bitmap, blob] = await Promise.all([
      createImageBitmap(grabCanvas),
      new Promise<Blob | null>((res) => grabCanvas.toBlob(res, 'image/jpeg', 0.82)),
    ]);
    if (!blob || ws?.readyState !== WebSocket.OPEN) { bitmap.close(); return; }
    const id = nextId++;
    const buf = new Uint8Array(4 + blob.size);
    new DataView(buf.buffer).setUint32(0, id, true);
    buf.set(new Uint8Array(await blob.arrayBuffer()), 4);
    pending.set(id, { bitmap, sentAt: performance.now(), w, h, mediaTime });
    ws.send(buf);
    if (frameSize.w !== w || frameSize.h !== h) { frameSize = { w, h }; relayout(); }
  } finally {
    grabbing = false;
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Results
function onFrame(buf: ArrayBuffer) {
  const n = new DataView(buf).getUint32(0, true);
  const head = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, n))) as FrameHeader;
  const entry = pending.get(head.id);
  for (const [id, p] of pending) if (id < head.id) { p.bitmap.close(); pending.delete(id); }
  if (!entry) return;
  pending.delete(head.id);

  const now = performance.now();
  if (stats.lastAt) {
    const inst = 1000 / Math.max(1, now - stats.lastAt);
    stats.fps = stats.fps ? stats.fps * 0.9 + inst * 0.1 : inst;
  }
  stats.lastAt = now;
  const lat = now - entry.sentAt;
  stats.latency = stats.latency ? stats.latency * 0.9 + lat * 0.1 : lat;

  let mesh = null;
  if (head.ok && head.t) {
    const off = 4 + n;
    const nv = config.num_vertices * 3;
    mesh = {
      vertices: new Uint16Array(buf, off, nv),
      landmarks: new Uint16Array(buf, off + nv * 2, NUM_LANDMARKS * 2),
      t: head.t,
    };
  }
  if (!running || (window as unknown as { __freeze?: boolean }).__freeze) { entry.bitmap.close(); return; }
  renderer.draw(entry.bitmap, entry.w, entry.h, head.K ?? null, mesh);
  lastShown?.close();
  lastShown = entry.bitmap;

  $('notice').hidden = head.ok;
  if (!head.ok) $('notice').textContent = head.info.reason === 'tracking lost' ? 'Tracking lost — searching…' : 'No face detected';
  updateBars(head.ok ? head.openxr ?? null : null);
  updateStats(head);
  if (recorder) {
    recFrames.push({
      t: source === 'camera' ? (entry.sentAt - recStart) / 1000 : recMediaClock(entry.mediaTime),
      id: head.id, ok: head.ok, openxr: head.openxr ?? null, rotations: head.rotations ?? null, translation: head.t ?? null,
    });
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Sources
async function startSource() {
  stopSource();
  lastMediaTime = -1;
  freshFrame = false;
  if (source === 'camera') {
    if (!navigator.mediaDevices?.getUserMedia) throw new Error('Camera unavailable: open this page over HTTPS or localhost.');
    const deviceId = $<HTMLSelectElement>('device').value;
    const useDevice = deviceId && !$('device').hidden;
    stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: useDevice
        ? { deviceId: { exact: deviceId }, width: { ideal: 1280 }, height: { ideal: 720 } }
        : { facingMode: facing, width: { ideal: 1280 }, height: { ideal: 720 } },
    });
    video.srcObject = stream;
    await listDevices();
  } else if (source === 'file') {
    const f = $<HTMLInputElement>('file').files?.[0];
    if (!f) throw new Error('Choose a video file first.');
    fileUrl = URL.createObjectURL(f);
    video.src = fileUrl;
    video.loop = true;
  } else {
    video.src = `/api/samples/${$<HTMLSelectElement>('sample').value || 0}`;
    video.loop = true;
  }
  watchFrames();
  await video.play();
}

function stopSource() {
  video.pause();
  stream?.getTracks().forEach((t) => t.stop());
  stream = null;
  video.srcObject = null;
  video.removeAttribute('src');
  video.load();
  if (fileUrl) { URL.revokeObjectURL(fileUrl); fileUrl = null; }
}

async function listDevices() {
  const devs = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === 'videoinput');
  const sel = $<HTMLSelectElement>('device');
  const current = stream?.getVideoTracks()[0]?.getSettings().deviceId;
  sel.innerHTML = devs.map((d, i) => `<option value="${d.deviceId}">${d.label || `Camera ${i + 1}`}</option>`).join('');
  if (current) sel.value = current;
  const many = devs.length > 1;
  sel.hidden = !many;
  $('device-label').hidden = !many;
  $('btn-flip').hidden = !many;
}

async function start() {
  if (running || starting) return;
  starting = true;
  setStartButton();
  try {
    await startSource();
    sendJson({ type: 'reset' });
    running = true;
    $('empty').hidden = true;
    $('toolbar').hidden = false;
    $('stats').hidden = !$('btn-stats').classList.contains('on');
    $('compare').hidden = !$('btn-compare').classList.contains('on');
    placeSplit();   // stop() hid the split, so the renderer must be told again
  } catch (e) {
    stopSource();
    const msg = e instanceof Error ? e.message : String(e);
    showNotice(/Permission|NotAllowed/i.test(msg) ? 'Camera permission was denied.' : msg, 5000);
  } finally {
    starting = false;
    setStartButton();
  }
}

function stop() {
  if (!running) return;
  running = false;
  if (recorder) stopRecording();
  stopSource();
  renderer.clear();
  lastShown?.close();
  lastShown = null;
  for (const p of pending.values()) p.bitmap.close();
  pending.clear();
  $('empty').hidden = false;
  $('toolbar').hidden = true;
  $('stats').hidden = true;
  $('notice').hidden = true;
  $('compare').hidden = true;
  updateBars(null);
  setStartButton();
}

async function restart() {
  const wasRecording = !!recorder;
  if (wasRecording) stopRecording();
  stop();
  await start();
}

function setStartButton() {
  const b = $<HTMLButtonElement>('btn-start');
  b.disabled = starting;
  b.textContent = starting ? 'Starting…' : running ? 'Stop' : 'Start';
  b.classList.toggle('stop', running);
}

// ---------------------------------------------------------------------------------------------------------------
// Recording (composited video + blendshapes)
function pickMime(): string {
  const options = ['video/mp4;codecs=avc1.42E01E', 'video/mp4', 'video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/webm'];
  return options.find((m) => typeof MediaRecorder !== 'undefined' && MediaRecorder.isTypeSupported(m)) ?? '';
}

function startRecording() {
  const mime = pickMime();
  recorder = new MediaRecorder(renderer.canvas.captureStream(30), mime ? { mimeType: mime, videoBitsPerSecond: 8_000_000 } : undefined);
  recChunks = [];
  recFrames = [];
  recorder.ondataavailable = (e) => { if (e.data.size) recChunks.push(e.data); };
  recorder.onstop = finishRecording;
  recorder.start(500);
  recStart = performance.now();
  recLastMedia = -1;
  recMediaOffset = 0;
  $('rec-badge').hidden = false;
  $('rec-time').textContent = '0:00';
  $('rec-label').textContent = 'Stop recording';
  $('btn-record').classList.add('recording');
  recTimer = window.setInterval(() => { $('rec-time').textContent = clock((performance.now() - recStart) / 1000); }, 250);
}

function stopRecording() {
  recorder?.stop();
  clearInterval(recTimer);
  $('rec-badge').hidden = true;
  $('rec-label').textContent = 'Record';
  $('btn-record').classList.remove('recording');
}

const clock = (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;
const kb = (b: Blob) => (b.size > 1e6 ? `${(b.size / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round(b.size / 1e3))} kB`);

function stamp() {
  const d = new Date();
  const p = (x: number) => String(x).padStart(2, '0');
  return `${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}-${p(d.getHours())}${p(d.getMinutes())}${p(d.getSeconds())}`;
}

function finishRecording() {
  const r = recorder;
  recorder = null;
  const mime = r?.mimeType || 'video/webm';
  const ext = mime.includes('mp4') ? 'mp4' : 'webm';
  const name = `gnm-${stamp()}`;
  const names = config.openxr_names;
  const videoBlob = new Blob(recChunks, { type: mime });
  const json = new Blob([JSON.stringify({
    format: 'gnm-openxr-blendshapes',
    version: 1,
    blendshape_names: names,
    preset: session?.preset,
    models: { landmarks: session?.landmarks, gmr: session?.gmr, fit_steps: session?.fit_steps },
    source,
    frames: recFrames.map((f) => ({
      time: Number(f.t.toFixed(4)), id: f.id, tracked: f.ok,
      blendshapes: f.openxr, head_rotation_axis_angle: f.rotations?.[1] ?? null,
      neck_rotation_axis_angle: f.rotations?.[0] ?? null, translation_m: f.translation,
    })),
  })], { type: 'application/json' });
  const csv = new Blob([[['time', 'tracked', ...names].join(','),
    ...recFrames.map((f) => [f.t.toFixed(4), f.ok ? 1 : 0, ...(f.openxr ?? names.map(() => ''))].join(','))].join('\n')],
  { type: 'text/csv' });

  const links = $('dl-links');
  for (const a of links.querySelectorAll('a')) URL.revokeObjectURL(a.href);
  const link = (blob: Blob, file: string, label: string) =>
    `<a href="${URL.createObjectURL(blob)}" download="${file}">${label} <small>${kb(blob)}</small></a>`;
  links.innerHTML = link(videoBlob, `${name}.${ext}`, `Video (.${ext})`) +
    link(json, `${name}.json`, 'Blendshapes (.json)') + link(csv, `${name}.csv`, 'Blendshapes (.csv)');
  $('dl-info').textContent = `${recFrames.length} frames · ${clock((performance.now() - recStart) / 1000)}`;
  $('downloads').hidden = false;
}

// ---------------------------------------------------------------------------------------------------------------
// UI helpers
function setStatus(state: 'on' | 'off' | 'busy', text: string) {
  $('status').dataset.state = state;
  $('status-text').textContent = text;
}

let noticeTimer = 0;
function showNotice(text: string, ms: number) {
  const el = $('notice');
  el.textContent = text;
  el.hidden = false;
  clearTimeout(noticeTimer);
  noticeTimer = window.setTimeout(() => { el.hidden = true; }, ms);
}

function setSeg(id: string, attr: string, value: string) {
  for (const b of $(id).querySelectorAll<HTMLButtonElement>('button')) b.classList.toggle('on', b.dataset[attr] === value);
}

function relayout() {
  if (!renderer || !frameSize.w) return;
  const stage = $('stage');
  stage.style.aspectRatio = window.matchMedia(MOBILE).matches ? `${frameSize.w} / ${frameSize.h}` : '';
  renderer.fit(frameSize.w, frameSize.h, stage.getBoundingClientRect());
  placeSplit();
}

/** Positions the compare line over the canvas (which may be letterboxed inside the stage). */
function placeSplit() {
  const c = $('view').getBoundingClientRect();
  const s = $('stage').getBoundingClientRect();
  $('compare').style.setProperty('--x', `${c.left - s.left + split * c.width}px`);
  $('compare').style.setProperty('--top', `${c.top - s.top}px`);
  $('compare').style.setProperty('--h', `${c.height}px`);
  renderer.split = $('compare').hidden ? null : split;
}

function setSource(s: Source) {
  source = s;
  setSeg('source-seg', 'source', s);
  $('camera-fields').hidden = s !== 'camera';
  $('file-fields').hidden = s !== 'file';
  $('sample-fields').hidden = s !== 'sample';
  setMirror(s === 'camera' && facing === 'user');
}

function setMirror(on: boolean) {
  renderer.mirror = on;
  $('btn-mirror').classList.toggle('on', on);
  if (!running) return;
  renderer.redraw();
}

function buildControls() {
  // tabs
  for (const t of document.querySelectorAll<HTMLButtonElement>('.tabs button')) {
    t.onclick = () => {
      for (const b of document.querySelectorAll<HTMLButtonElement>('.tabs button')) b.classList.toggle('on', b === t);
      for (const p of document.querySelectorAll<HTMLElement>('.tab-page')) p.hidden = p.dataset.page !== t.dataset.tab;
    };
  }

  // start screen
  for (const b of document.querySelectorAll<HTMLButtonElement>('[data-start]')) {
    b.onclick = () => {
      const s = b.dataset.start as Source;
      setSource(s);
      if (s === 'file') $<HTMLInputElement>('file').click();
      else void start();
    };
  }
  if (!window.isSecureContext) $('secure-warning').hidden = false;

  // source
  for (const b of $('source-seg').querySelectorAll<HTMLButtonElement>('button')) {
    b.onclick = () => { setSource(b.dataset.source as Source); if (running) void restart(); };
  }
  for (const b of $('facing-seg').querySelectorAll<HTMLButtonElement>('button')) {
    b.onclick = () => {
      facing = b.dataset.facing as Facing;
      setSeg('facing-seg', 'facing', facing);
      $<HTMLSelectElement>('device').hidden = true;
      setMirror(facing === 'user');
      if (running && source === 'camera') void restart();
    };
  }
  $('device').onchange = () => { if (running) void restart(); };
  $<HTMLInputElement>('file').onchange = () => {
    const f = $<HTMLInputElement>('file').files?.[0];
    $('file-name').textContent = f ? f.name : 'Choose a video…';
    if (!f) return;
    setSource('file');
    if (running) void restart(); else void start();
  };
  $('sample').onchange = () => { if (running && source === 'sample') void restart(); };
  $('btn-start').onclick = () => (running ? stop() : void start());

  // toolbar
  $('btn-stop').onclick = stop;
  $('btn-record').onclick = () => (recorder ? stopRecording() : startRecording());
  $('btn-flip').onclick = () => {
    const sel = $<HTMLSelectElement>('device');
    if (sel.options.length > 1) sel.selectedIndex = (sel.selectedIndex + 1) % sel.options.length;
    void restart();
  };
  $('btn-mirror').onclick = () => setMirror(!renderer.mirror);
  $('btn-mirror').classList.toggle('on', renderer.mirror);
  $('btn-compare').onclick = () => {
    const on = !$('btn-compare').classList.contains('on');
    $('btn-compare').classList.toggle('on', on);
    $('compare').hidden = !on || !running;
    placeSplit();
    renderer.redraw();
  };
  $('btn-stats').onclick = () => {
    const on = !$('btn-stats').classList.contains('on');
    $('btn-stats').classList.toggle('on', on);
    $('stats').hidden = !on || !running;
  };
  $('st-more').onclick = () => { $('st-detail').hidden = !$('st-detail').hidden; };
  $('dl-close').onclick = () => { $('downloads').hidden = true; };

  // compare handle drag
  const handle = $('compare').querySelector<HTMLElement>('.compare-handle')!;
  handle.onpointerdown = (e) => {
    handle.setPointerCapture(e.pointerId);
    const move = (ev: PointerEvent) => {
      const c = $('view').getBoundingClientRect();
      split = Math.min(1, Math.max(0, (ev.clientX - c.left) / c.width));
      placeSplit();
      renderer.redraw();
    };
    handle.onpointermove = move;
    handle.onpointerup = () => { handle.onpointermove = null; };
  };

  // model
  $('preset-cards').innerHTML = Object.entries(config.presets).map(([k, p]) => {
    const [title, model, speed] = p.label.split(' · ');
    return `<button class="card" data-preset="${k}"><b>${title}</b><span class="speed">${speed ?? ''}</span>
      <span class="meta">${PRESET_TEXT[k] ?? ''} ${model ? `<br>${model}, ${p.fit_steps} fitting iterations` : ''}</span></button>`;
  }).join('');
  for (const c of $('preset-cards').querySelectorAll<HTMLButtonElement>('.card')) {
    c.onclick = () => {
      selectedPreset = c.dataset.preset!;
      for (const o of $('preset-cards').querySelectorAll<HTMLElement>('.card')) o.classList.toggle('on', o === c);
      c.classList.add('loading');
      setStatus('busy', 'Switching model…');
      sendConfig();
    };
  }
  $('steps').innerHTML = `<option value="">Preset default</option>` +
    config.step_choices.map((s) => `<option value="${s}">${s === 0 ? '0 — regression only' : s}</option>`).join('');
  $('steps').onchange = sendConfig;
  let fovTimer = 0;
  $<HTMLInputElement>('fov').oninput = (e) => {
    $('fov-out').textContent = `${(e.target as HTMLInputElement).value}°`;
    clearTimeout(fovTimer);
    fovTimer = window.setTimeout(sendConfig, 200);
  };
  const modelLabel = (o: string) => o.replace('edge', 'Edge XXS').replace('large', 'ViT-Large').replace('_fp', ' · FP').replace(/^fp/, 'FP');
  $('lm-model').innerHTML = `<option value="">Preset default</option>` +
    config.landmark_options.map((o) => `<option value="${o}">${modelLabel(o)}</option>`).join('');
  $('gmr-model').innerHTML = `<option value="">Preset default</option>` +
    config.gmr_options.map((o) => `<option value="${o}">ViT-Large · ${o.toUpperCase()}</option>`).join('');
  $('lm-model').onchange = sendConfig;
  $('gmr-model').onchange = sendConfig;

  // display
  for (const b of $('mesh-seg').querySelectorAll<HTMLButtonElement>('button')) {
    b.onclick = () => { renderer.mode = b.dataset.mesh as MeshMode; setSeg('mesh-seg', 'mesh', renderer.mode); renderer.redraw(); };
  }
  const setColor = (hex: string, fromSwatch: boolean) => {
    renderer.setSkinColor(hex);
    for (const s of $('swatches').querySelectorAll<HTMLButtonElement>('button')) s.classList.toggle('on', fromSwatch && s.dataset.color === hex);
    renderer.redraw();
  };
  for (const s of $('swatches').querySelectorAll<HTMLButtonElement>('button')) {
    s.onclick = () => { $<HTMLInputElement>('skin-color').value = s.dataset.color!; setColor(s.dataset.color!, true); };
  }
  $<HTMLInputElement>('skin-color').oninput = (e) => setColor((e.target as HTMLInputElement).value, false);
  $<HTMLInputElement>('opacity').oninput = (e) => {
    const v = Number((e.target as HTMLInputElement).value);
    renderer.setOpacity(v);
    $('opacity-out').textContent = `${Math.round(v * 100)}%`;
    renderer.redraw();
  };
  const applyAO = () => {
    const on = $<HTMLInputElement>('ao-on').checked;
    const v = Number($<HTMLInputElement>('ao-strength').value);
    $('ao-out').textContent = `${Math.round(v * 100)}%`;
    $<HTMLInputElement>('ao-strength').disabled = !on;
    if (renderer.ao) { renderer.ao.enabled = on; renderer.ao.uniforms.uAOStrength.value = on ? v : 0; }
    renderer.redraw();
  };
  $<HTMLInputElement>('ao-on').onchange = applyAO;
  $<HTMLInputElement>('ao-strength').oninput = applyAO;
  applyAO();   // off by default (index.html)
  $<HTMLInputElement>('show-video').onchange = (e) => { renderer.showVideo = (e.target as HTMLInputElement).checked; renderer.redraw(); };
  $<HTMLInputElement>('show-points').onchange = (e) => { renderer.showPoints = (e.target as HTMLInputElement).checked; renderer.redraw(); };

  // keyboard: space = start/stop, R = record, C = compare
  window.addEventListener('keydown', (e) => {
    const tag = (e.target as HTMLElement).tagName;
    if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA' || e.metaKey || e.ctrlKey) return;
    if (e.code === 'Space') { e.preventDefault(); if (running) stop(); else void start(); }
    else if (e.key === 'r' && running) { if (recorder) stopRecording(); else startRecording(); }
    else if (e.key === 'c' && running) $('btn-compare').click();
  });
}

// ---------------------------------------------------------------------------------------------------------------
// Blendshape bars, grouped by face region
const REGIONS: [string, RegExp][] = [
  ['Brows', /brow/],
  ['Eyes', /^(eyes|lid|upper_lid)/],
  ['Cheeks', /^(cheek|dimpler)/],
  ['Nose', /^nose/],
  ['Jaw & chin', /^(jaw|chin)/],
  ['Lips & mouth', /^(lip|lips|mouth|lower_lip|upper_lip)/],
  ['Tongue', /^tongue/],
];

function prettyName(n: string): string {
  const m = n.match(/^(.*?)(?:_(l|r|lb|lt|rb|rt|b|t))?$/)!;
  const base = m[1].replace(/_/g, ' ');
  const side = m[2] ? ` ${m[2].toUpperCase()}` : '';
  return base.charAt(0).toUpperCase() + base.slice(1) + side;
}

interface Bar { row: HTMLElement; fill: HTMLElement; val: HTMLElement; name: string; value: number; group: number }
let bars: Bar[] = [];
let sortMode: 'group' | 'active' = 'group';
let lastSort = 0;

function buildBars() {
  const box = $('bars');
  const groupOf = (n: string) => { const i = REGIONS.findIndex(([, re]) => re.test(n)); return i < 0 ? REGIONS.length : i; };
  bars = config.openxr_names.map((name) => {
    const row = document.createElement('div');
    row.className = 'bar';
    row.dataset.name = name;
    row.innerHTML = `<span class="n" title="${name}">${prettyName(name)}</span><span class="t"><span class="f"></span></span><span class="v">–</span>`;
    return { row, fill: row.querySelector<HTMLElement>('.f')!, val: row.querySelector<HTMLElement>('.v')!, name, value: 0, group: groupOf(name) };
  });
  renderBarOrder();
  void box;
  $<HTMLInputElement>('bs-filter').oninput = applyFilter;
  for (const b of $('bs-sort').querySelectorAll<HTMLButtonElement>('button')) {
    b.onclick = () => { sortMode = b.dataset.sort as typeof sortMode; setSeg('bs-sort', 'sort', sortMode); renderBarOrder(); };
  }
}

function renderBarOrder() {
  const box = $('bars');
  box.replaceChildren();
  if (sortMode === 'group') {
    for (let g = 0; g <= REGIONS.length; g++) {
      const items = bars.filter((b) => b.group === g);
      if (!items.length) continue;
      const h = document.createElement('div');
      h.className = 'bar-group';
      h.textContent = REGIONS[g]?.[0] ?? 'Other';
      box.append(h, ...items.map((b) => b.row));
    }
  } else {
    box.append(...[...bars].sort((a, b) => b.value - a.value).map((b) => b.row));
  }
  applyFilter();
}

function applyFilter() {
  const q = $<HTMLInputElement>('bs-filter').value.toLowerCase().trim().replace(/\s+/g, '_');
  for (const b of bars) b.row.hidden = !!q && !b.name.includes(q);
  for (const h of $('bars').querySelectorAll<HTMLElement>('.bar-group')) {
    let el = h.nextElementSibling as HTMLElement | null, any = false;
    while (el && !el.classList.contains('bar-group')) { if (!el.hidden) any = true; el = el.nextElementSibling as HTMLElement | null; }
    h.hidden = !any;
  }
}

function updateBars(values: number[] | null) {
  for (let i = 0; i < bars.length; i++) {
    const b = bars[i];
    const v = values ? values[i] : 0;
    b.value = v;
    const c = Math.max(0, Math.min(1, v));
    b.fill.style.width = `${c * 100}%`;
    b.val.textContent = values ? v.toFixed(2) : '–';
    b.row.classList.toggle('hot', c > 0.3);
  }
  if (sortMode === 'active' && performance.now() - lastSort > 400) { lastSort = performance.now(); renderBarOrder(); }
}

// ---------------------------------------------------------------------------------------------------------------
// Statistics
const fmt = (x?: number) => (x === undefined ? '–' : x.toFixed(1));
function updateStats(h: FrameHeader) {
  setStatus('on', `Connected · ${stats.fps.toFixed(0)} fps`);
  if ($('stats').hidden) return;
  const info = h.info as Record<string, number | string | boolean>;
  $('st-fps').textContent = stats.fps.toFixed(0);
  $('st-lat').textContent = stats.latency.toFixed(0);
  $('st-err').textContent = h.ok ? Number(info.residual_px).toFixed(1) : '–';
  if ($('st-detail').hidden) return;
  const t = h.timings;
  $('st-detail').textContent = [
    `server   ${h.server_ms.toFixed(1)} ms   (jpeg ${h.jpeg_kb} kB, decode ${h.decode_ms} ms)`,
    `  roi ${fmt(t.detect)}  landmarks ${fmt(t.landmarks)}  regression ${fmt(t.gmr)}`,
    `  fitting ${fmt(t.fit)}  openxr ${fmt(t.openxr)}`,
    `models   ${info.landmarks_model} + gmr ${info.gmr_model}, ${info.fit_steps} iterations`,
    `frame    ${h.w}×${h.h}${h.dropped ? `   dropped ${h.dropped}` : ''}`,
  ].join('\n');
}

init().catch((e) => {
  console.error(e);
  setStatus('off', 'Failed to load');
  $('empty').querySelector('.empty-card')!.innerHTML = `<h2>Could not load</h2><p>${e instanceof Error ? e.message : e}</p>`;
});
