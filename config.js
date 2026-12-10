export const MODEL = 'Xenova/siglip-base-patch16-224';
export const VISION_DTYPE = 'q8';
export const TEXT_DTYPE = 'q4f16';
export const DIM = 768;
// From the model weights: logit_scale = exp(4.764997), logit_bias = -12.932437.
export const LOGIT_SCALE = Math.exp(4.764997);
export const LOGIT_BIAS = -12.932437;
