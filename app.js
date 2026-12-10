import { MODEL, VISION_DTYPE, TEXT_DTYPE, DIM, LOGIT_SCALE, LOGIT_BIAS } from './config.js';
import { normalize, score, prepText } from './score.js';

const $ = (id) => document.getElementById(id);
const captionsMeta = fetch('captions.json').then((r) => r.json());
let bank, lib, vision, text;

async function getBank() {
  if (bank) return bank;
  const [{ q, captions }, buf] = await Promise.all([captionsMeta, fetch('captions.bin').then((r) => r.arrayBuffer())]);
  bank = { scale: LOGIT_SCALE, bias: LOGIT_BIAS, captions, vecs: Float32Array.from(new Int8Array(buf), (x) => x * q) };
  return bank;
}

async function getLib() {
  if (lib) return lib;
  lib = await import('./vendor/transformers.min.js');
  lib.env.allowRemoteModels = false;
  lib.env.allowLocalModels = true;
  lib.env.localModelPath = new URL('models/', location.href).href;
  lib.env.backends.onnx.wasm.wasmPaths = new URL('vendor/', location.href).href;
  return lib;
}

const progress = {};
const progress_callback = (p) => {
  if (p.status !== 'progress') return;
  progress[p.file] = p;
  const loaded = Object.values(progress).reduce((a, x) => a + x.loaded, 0);
  const total = Object.values(progress).reduce((a, x) => a + x.total, 0);
  $('status').textContent = `Downloading model… ${Math.round((loaded / total) * 100)}%`;
};

async function getVision() {
  if (vision) return vision;
  const { AutoImageProcessor, SiglipVisionModel, RawImage } = await getLib();
  const [processor, model] = await Promise.all([
    AutoImageProcessor.from_pretrained(MODEL),
    SiglipVisionModel.from_pretrained(MODEL, { dtype: VISION_DTYPE, progress_callback }),
  ]);
  vision = async (url) => normalize((await model(await processor(await RawImage.fromURL(url)))).pooler_output.data);
  return vision;
}

async function getText() {
  if (text) return text;
  const { AutoTokenizer, SiglipTextModel } = await getLib();
  const [tokenizer, model] = await Promise.all([
    AutoTokenizer.from_pretrained(MODEL),
    SiglipTextModel.from_pretrained(MODEL, { dtype: TEXT_DTYPE, progress_callback }),
  ]);
  const cache = new Map();
  text = async (captions) => {
    const todo = captions.filter((c) => !cache.has(c));
    if (todo.length) {
      const { pooler_output } = await model(tokenizer(todo.map(prepText), { padding: 'max_length', truncation: true, max_length: 64 }));
      todo.forEach((c, i) => cache.set(c, normalize(pooler_output.data.subarray(i * DIM, (i + 1) * DIM))));
    }
    return captions.map((c) => cache.get(c));
  };
  return text;
}

async function withCustom(base, custom) {
  if (!custom.length) return base;
  const embs = await (await getText())(custom);
  const vecs = new Float32Array(base.vecs.length + custom.length * DIM);
  vecs.set(base.vecs);
  embs.forEach((e, i) => vecs.set(e, base.vecs.length + i * DIM));
  return { ...base, captions: [...base.captions, ...custom.map((c) => `★ ${c}`)], vecs };
}

function show(src, scores) {
  $('result').hidden = false;
  $('preview').src = src;
  $('caption').textContent = scores[0].caption;
  $('scores').innerHTML = '';
  for (const { caption, prob, match } of scores.slice(0, 5)) {
    const li = document.createElement('li');
    li.title = `Raw SigLIP match: ${(match * 100).toFixed(2)}%`;
    li.innerHTML = `<span></span><span class="bar"><i style="width:${prob * 100}%"></i></span><span class="pct">${(prob * 100).toFixed(1)}%</span>`;
    li.firstChild.textContent = caption;
    $('scores').append(li);
  }
  $('result').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

const clearActive = () => document.querySelectorAll('.gallery img').forEach((i) => i.classList.remove('active'));

async function loadGallery() {
  const items = await (await fetch('examples/examples.json')).json();
  for (const ex of items) {
    const img = document.createElement('img');
    img.src = ex.image;
    img.alt = img.title = ex.scores[0].caption;
    img.onclick = () => {
      clearActive();
      img.classList.add('active');
      show(ex.image, ex.scores);
    };
    $('gallery').append(img);
  }
  $('gallery').firstChild?.click();
}

async function loadCaptionList() {
  const { captions } = await captionsMeta;
  $('captionCount').textContent = `View all ${captions.length.toLocaleString()} captions`;
  const render = (q = '') => {
    const hits = captions.filter((c) => c.toLowerCase().includes(q)).slice(0, 500);
    $('captionItems').replaceChildren(...hits.map((c) => Object.assign(document.createElement('li'), { textContent: c })));
  };
  $('captionFilter').oninput = (e) => render(e.target.value.toLowerCase());
  $('captionFilter').title = 'Shows up to 500 matches';
  render();
}

$('file').onchange = async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const url = URL.createObjectURL(file);
  const custom = [...new Set($('custom').value.split('\n').map((s) => s.trim()).filter(Boolean))];
  try {
    $('status').textContent = 'Loading model…';
    const [embed, base] = await Promise.all([getVision(), getBank()]);
    const b = await withCustom(base, custom);
    $('status').textContent = 'Analyzing…';
    const scores = score(await embed(url), b);
    clearActive();
    show(url, scores);
    $('status').textContent = '';
  } catch (err) {
    $('status').textContent = `Error: ${err.message}`;
  }
  e.target.value = '';
};

loadCaptionList();
loadGallery();
