// Builds captions.json + captions.bin (int8 caption embeddings) and examples/examples.json.
// Run: npm install && npm run precompute   (on macOS, `pip install onnx` enables CoreML/ANE)
import { AutoTokenizer, AutoProcessor, SiglipTextModel, SiglipVisionModel, RawImage, env } from '@huggingface/transformers';
import ort from 'onnxruntime-node';
import { execFileSync } from 'node:child_process';
import { existsSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { MODEL, VISION_DTYPE, DIM, LOGIT_SCALE as scale, LOGIT_BIAS as bias } from '../config.js';
import { normalize, score, prepText } from '../score.js';

const BATCH = 50, SEQ = 64;
const captions = JSON.parse(readFileSync('scripts/coco_captions.json', 'utf8'));
const tokenizer = await AutoTokenizer.from_pretrained(MODEL);
const tok = (t) => tokenizer(t.map(prepText), { padding: 'max_length', truncation: true, max_length: SEQ });
const cpuOpts = { session_options: { intraOpNumThreads: 2 } };

async function textEncoder() {
  if (process.platform === 'darwin') {
    try {
      const src = `${env.cacheDir}${MODEL}/onnx/text_model.onnx`;
      if (!existsSync(src)) await SiglipTextModel.from_pretrained(MODEL, { dtype: 'fp32' }); // download
      const dst = `scripts/.cache/text_b${BATCH}.onnx`;
      if (!existsSync(dst)) {
        execFileSync('mkdir', ['-p', 'scripts/.cache']);
        execFileSync('python3', ['scripts/make_static.py', src, dst, BATCH, SEQ], { stdio: 'inherit' });
      }
      const s = await ort.InferenceSession.create(dst, { executionProviders: [{ name: 'coreml', coreMlFlags: 0x010 }], logSeverityLevel: 3 });
      console.log('Text encoder: CoreML');
      return async (batch) => {
        const ids = tok([...batch, ...Array(BATCH - batch.length).fill('')]).input_ids;
        const { pooler_output } = await s.run({ input_ids: new ort.Tensor('int64', ids.data, ids.dims) });
        return Array.from({ length: batch.length }, (_, k) => pooler_output.data.subarray(k * DIM, (k + 1) * DIM));
      };
    } catch (e) {
      console.warn('CoreML unavailable, using CPU:', e.message);
    }
  }
  const m = await SiglipTextModel.from_pretrained(MODEL, { dtype: 'fp32', ...cpuOpts });
  console.log('Text encoder: CPU');
  return async (batch) => (await m(tok(batch))).pooler_output.tolist();
}

// Skip the (slow) text encoding when captions are unchanged since the last run.
const prev = existsSync('captions.json') && existsSync('captions.bin') ? JSON.parse(readFileSync('captions.json', 'utf8')) : null;
let vecs;
if (prev && JSON.stringify(prev.captions) === JSON.stringify(captions)) {
  console.log('Captions unchanged, reusing captions.bin');
  vecs = Float32Array.from(new Int8Array(readFileSync('captions.bin').buffer.slice(0)), (x) => x * prev.q);
} else {
  const encode = await textEncoder();
  vecs = new Float32Array(captions.length * DIM);
  for (let i = 0; i < captions.length; i += BATCH) {
    (await encode(captions.slice(i, i + BATCH))).forEach((v, k) => vecs.set(normalize(v), (i + k) * DIM));
    process.stdout.write(`\r${Math.min(i + BATCH, captions.length)}/${captions.length}`);
  }
  console.log();

  let qmax = 0;
  for (const x of vecs) qmax = Math.max(qmax, Math.abs(x));
  const q = qmax / 127;
  writeFileSync('captions.bin', Int8Array.from(vecs, (x) => Math.round(x / q)));
  writeFileSync('captions.json', JSON.stringify({ q, captions }));
}

const processor = await AutoProcessor.from_pretrained(MODEL);
const vision = await SiglipVisionModel.from_pretrained(MODEL, { dtype: VISION_DTYPE, ...cpuOpts });
const bank = { scale, bias, captions, vecs };
const out = [];
const FIRST = 'living-room.webp'; // shown first in the gallery
for (const f of readdirSync('examples').filter((f) => /\.(jpe?g|png|webp)$/i.test(f)).sort((a, b) => (b === FIRST) - (a === FIRST))) {
  const { pooler_output } = await vision(await processor(await RawImage.read(`examples/${f}`)));
  const emb = normalize(pooler_output.data);
  const scores = score(emb, bank, 10);
  out.push({ image: `examples/${f}`, emb: Array.from(emb, (x) => +x.toFixed(4)), scores: scores.map((s) => ({ ...s, prob: +s.prob.toFixed(5), match: +s.match.toFixed(5) })) });
  console.log(f, '→', scores[0].caption);
}
writeFileSync('examples/examples.json', JSON.stringify(out));
