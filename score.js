// SigLIP was trained on lowercased text without trailing punctuation.
export const prepText = (s) => s.toLowerCase().trim().replace(/[.!?]+$/, '');

export const normalize = (v) => {
  let n = 0;
  for (const x of v) n += x * x;
  n = Math.sqrt(n);
  return Float32Array.from(v, (x) => x / n);
};

// vecs: flat Float32Array of normalized caption embeddings (n * dim).
// prob: softmax across captions (relative). match: SigLIP sigmoid (absolute).
export function score(img, { scale, bias, captions, vecs }, top = 5) {
  const dim = img.length;
  const logits = new Float32Array(captions.length);
  for (let i = 0; i < captions.length; i++) {
    let d = 0;
    for (let j = 0, o = i * dim; j < dim; j++) d += vecs[o + j] * img[j];
    logits[i] = scale * d + bias;
  }
  let max = -Infinity;
  for (const l of logits) max = Math.max(max, l);
  let sum = 0;
  for (const l of logits) sum += Math.exp(l - max);
  return [...logits.keys()]
    .sort((a, b) => logits[b] - logits[a])
    .slice(0, top)
    .map((i) => ({ caption: captions[i], prob: Math.exp(logits[i] - max) / sum, match: 1 / (1 + Math.exp(-logits[i])) }));
}
