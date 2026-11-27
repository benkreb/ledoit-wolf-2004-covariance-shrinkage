/**
 * How close is delta* to the best intensity?
 *
 * Two different "best" values. For one sample, the delta that minimises the
 * distance to the true Sigma (the oracle). Across samples, the fixed delta
 * that minimises the expected loss, delta_E = E<Sigma - S, F - S> /
 * E||F - S||^2, which is what the formula aims at. The last column is how
 * much the average loss with delta* exceeds the loss with delta_E.
 */
import { blend, buildUniverse, drawSample, frobenius2, oracleDelta, shrinkage } from '../src/index';

console.log(['N', 'T', 'corr', 'mean d*', 'oracle', 'delta_E', 'excess', 'vs S'].map((c) => c.padStart(9)).join(''));
for (const [assets, periods, correlation] of [
  [20, 60, 0.25],
  [30, 30, 0.25],
  [10, 240, 0.1],
  [20, 120, 0.1],
  [10, 30, 0.4],
  [20, 60, 0.4],
] as const) {
  const universe = buildUniverse({ assets, correlation });
  const results = Array.from({ length: 150 }, (_, k) =>
    shrinkage(drawSample(universe.means, universe.covariance, periods, 5000 + k)),
  );
  let numerator = 0;
  let denominator = 0;
  let oracle = 0;
  for (const r of results) {
    oracle += oracleDelta(r.sample, r.target, universe.covariance);
    for (let i = 0; i < assets; i += 1) {
      for (let j = 0; j < assets; j += 1) {
        const step = (r.target[i]?.[j] ?? 0) - (r.sample[i]?.[j] ?? 0);
        numerator += ((universe.covariance[i]?.[j] ?? 0) - (r.sample[i]?.[j] ?? 0)) * step;
        denominator += step * step;
      }
    }
  }
  const best = Math.min(1, Math.max(0, numerator / denominator));
  const loss = (pick: (r: (typeof results)[number]) => number[][]) =>
    results.reduce((sum, r) => sum + frobenius2(pick(r), universe.covariance), 0);
  const withDelta = loss((r) => r.shrunk);
  const withBest = loss((r) => blend(r.sample, r.target, best));
  const withSample = loss((r) => r.sample);
  const mean = results.reduce((sum, r) => sum + r.delta, 0) / results.length;
  console.log(
    [
      String(assets),
      String(periods),
      correlation.toFixed(2),
      mean.toFixed(3),
      (oracle / results.length).toFixed(3),
      best.toFixed(3),
      `${((withDelta / withBest - 1) * 100).toFixed(1)}%`,
      `${((1 - withDelta / withSample) * 100).toFixed(1)}%`,
    ]
      .map((c) => c.padStart(9))
      .join(''),
  );
}
console.log('\nexcess: average loss with delta* over the loss with delta_E');
console.log('vs S:   reduction in average loss against the sample matrix (negative: shrinkage hurt)');
