/**
 * When the sample covariance matrix breaks down.
 *
 * N fixed, T = N / ratio. Condition number of the sample matrix S and of the
 * shrunk matrix, and the largest absolute weight of the minimum-variance
 * portfolio built from each. Geometric mean of four nested samples. Once
 * N >= T, S has no inverse.
 */
import { runConditionSweep } from '../src/index';

const ratios = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1, 1.25, 1.5, 2];
let result;
for (const step of runConditionSweep({ assets: 20, correlation: 0.25, ratios, draws: 4, seed: 2004 })) {
  result = step;
}
if (result === undefined) throw new Error('empty sweep');

const fmt = (value: number | null, digits: number) =>
  value === null ? '-' : Number.isFinite(value) ? value.toFixed(digits) : 'no inverse';
console.log('N = 20, mean correlation 0.25, mean of 4 samples\n');
console.log(['N/T', 'T', 'cond S', 'cond shrunk', '|w| S', '|w| shrunk', 'delta*'].map((c) => c.padStart(12)).join(''));
for (const p of result.points) {
  console.log(
    [
      p.ratio.toFixed(2),
      String(p.periods),
      fmt(p.sample, 0),
      fmt(p.shrunk, 0),
      fmt(p.sampleWeight, 3),
      fmt(p.shrunkWeight, 3),
      p.delta.toFixed(3),
    ]
      .map((c) => c.padStart(12))
      .join(''),
  );
}
