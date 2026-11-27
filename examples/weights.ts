/**
 * Effect on the portfolio: Michaud's weight scatter with and without
 * shrinkage. Fifty samples from one true universe; in each the expected
 * returns come from the sample, the covariance matrix from S or from the
 * shrunk estimate. Printed: the standard deviation of each asset's weight,
 * averaged over the assets. A third line uses the true expected returns
 * with the shrunk covariance, to show how much of what is left comes from mu.
 */
import {
  buildUniverse,
  dispersion,
  drawSample,
  meanVariance,
  runWeightScatter,
  shrinkage,
} from '../src/index';

for (const [assets, periods] of [
  [20, 60],
  [30, 35],
  [30, 20],
  [10, 240],
] as const) {
  let result;
  for (const step of runWeightScatter({ assets, correlation: 0.25, periods, draws: 50, riskAversion: 3, seed: 2004 })) {
    result = step;
  }
  if (result === undefined) throw new Error('empty run');
  const universe = buildUniverse({ assets, correlation: 0.25 });
  const trueMu = Array.from({ length: 50 }, (_, k) => {
    const estimate = shrinkage(drawSample(universe.means, universe.covariance, periods, 2004 + k));
    return meanVariance(estimate.shrunk, universe.means, 3) ?? [];
  });
  const sample = result.singular ? 'no inverse' : dispersion(result.sample).toFixed(3);
  console.log(
    `N = ${String(assets)}, T = ${String(periods)}:  S ${sample}   shrunk ${dispersion(result.shrunk).toFixed(3)}   shrunk with the true mu ${dispersion(trueMu).toFixed(3)}`,
  );
}
