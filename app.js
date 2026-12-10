import { MODEL, VISION_DTYPE, TEXT_DTYPE, DIM, LOGIT_SCALE, LOGIT_BIAS } from './config.js';
import { normalize, score, prepText } from './score.js';

const $ = (id) => document.getElementById(id);
const captionsMeta = fetch('captions.json').then((r) => r.json());
const custom = new Map(); // caption -> embedding
let bank, lib, vision, text;
let current; // { src, emb, scores? }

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

const progressTo = (el) => {
  const progress = {};
  return (p) => {
    if (p.status !== 'progress') return;
    progress[p.file] = p;
    const loaded = Object.values(progress).reduce((a, x) => a + x.loaded, 0);
    const total = Object.values(progress).reduce((a, x) => a + x.total, 0);
    el.textContent = `Downloading model… ${Math.round((loaded / total) * 100)}%`;
  };
};

async function getVision() {
  if (vision) return vision;
  const { AutoImageProcessor, SiglipVisionModel, RawImage } = await getLib();
  const [processor, model] = await Promise.all([
    AutoImageProcessor.from_pretrained(MODEL),
    SiglipVisionModel.from_pretrained(MODEL, { dtype: VISION_DTYPE, progress_callback: progressTo($('status')) }),
  ]);
  vision = async (url) => normalize((await model(await processor(await RawImage.fromURL(url)))).pooler_output.data);
  return vision;
}

async function getText() {
  if (text) return text;
  const { AutoTokenizer, SiglipTextModel } = await getLib();
  const [tokenizer, model] = await Promise.all([
    AutoTokenizer.from_pretrained(MODEL),
    SiglipTextModel.from_pretrained(MODEL, { dtype: TEXT_DTYPE, progress_callback: progressTo($('customStatus')) }),
  ]);
  text = async (captions) => {
    const { pooler_output } = await model(tokenizer(captions.map(prepText), { padding: 'max_length', truncation: true, max_length: 64 }));
    return captions.map((_, i) => normalize(pooler_output.data.subarray(i * DIM, (i + 1) * DIM)));
  };
  return text;
}

async function fullBank() {
  const base = await getBank();
  if (!custom.size) return base;
  const vecs = new Float32Array(base.vecs.length + custom.size * DIM);
  vecs.set(base.vecs);
  [...custom.values()].forEach((e, i) => vecs.set(e, base.vecs.length + i * DIM));
  return { ...base, captions: [...base.captions, ...[...custom.keys()].map((c) => `★ ${c}`)], vecs };
}

function render(scores) {
  $('caption').textContent = scores[0].caption;
  $('scores').innerHTML = '';
  const rows = scores.slice(0, 5).map((s, i) => ({ ...s, rank: i + 1 }));
  scores.forEach((s, i) => { if (i >= 5 && s.caption.startsWith('★')) rows.push({ ...s, rank: i + 1 }); });
  for (const { caption, prob, match, rank } of rows) {
    const li = document.createElement('li');
    li.title = `Rank #${rank}. Raw SigLIP match: ${(match * 100).toFixed(2)}%`;
    li.classList.toggle('mine', caption.startsWith('★'));
    li.classList.toggle('gap', rank > 5);
    li.innerHTML = `<span></span><span class="bar"><i style="width:${prob * 100}%"></i></span><span class="pct">${rank > 5 ? `#${rank}` : `${(prob * 100).toFixed(1)}%`}</span>`;
    li.firstChild.textContent = caption;
    $('scores').append(li);
  }
}

// Score the current photo; precomputed example scores are used when there are no custom captions.
async function rescore() {
  if (!current) return;
  if (!custom.size && current.scores) return render(current.scores);
  render(score(current.emb, await fullBank(), Infinity));
}

async function show(item) {
  current = item;
  $('result').hidden = false;
  $('preview').src = item.src;
  await rescore();
  $('result').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

function renderChips() {
  $('chips').replaceChildren(...[...custom.keys()].map((c) => {
    const chip = document.createElement('span');
    chip.className = 'chip';
    chip.textContent = `★ ${c}`;
    const x = Object.assign(document.createElement('button'), { textContent: '×', title: 'Remove' });
    x.onclick = () => { custom.delete(c); renderChips(); rescore(); };
    chip.append(x);
    return chip;
  }));
}

$('addCustom').onclick = async () => {
  const lines = [...new Set($('custom').value.split('\n').map((s) => s.trim()).filter((s) => s && !custom.has(s)))];
  if (!lines.length) return;
  const btn = $('addCustom');
  btn.disabled = true;
  try {
    $('customStatus').textContent = 'Loading text model…';
    const embs = await (await getText())(lines);
    lines.forEach((c, i) => custom.set(c, embs[i]));
    $('custom').value = '';
    renderChips();
    await rescore();
    $('customStatus').textContent = `Added ${lines.length} caption${lines.length > 1 ? 's' : ''} ★ — also used for other photos.`;
  } catch (err) {
    $('customStatus').textContent = `Error: ${err.message}`;
  }
  btn.disabled = false;
};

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
      show({ src: ex.image, emb: Float32Array.from(ex.emb), scores: ex.scores });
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
  try {
    $('status').textContent = 'Loading model…';
    const embed = await getVision();
    $('status').textContent = 'Analyzing…';
    const emb = await embed(url);
    clearActive();
    await show({ src: url, emb });
    $('status').textContent = '';
  } catch (err) {
    $('status').textContent = `Error: ${err.message}`;
  }
  e.target.value = '';
};

loadCaptionList();
loadGallery();
