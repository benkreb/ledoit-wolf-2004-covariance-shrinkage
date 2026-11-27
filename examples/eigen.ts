/**
 * Eigenvalue spectra: the true Sigma, the sample matrix S and the shrunk
 * matrix, largest first. The sample spectrum is wider than the true one;
 * shrinkage pulls it together. Computed with the Jacobi solver in
 * src/eigen.ts.
 */
import { buildUniverse, drawSample, jacobi, shrinkage } from '../src/index';

for (const [assets, periods] of [
  [20, 60],
  [30, 35],
] as const) {
  const universe = buildUniverse({ assets, correlation: 0.25 });
  const estimate = shrinkage(drawSample(universe.means, universe.covariance, periods, 2004));
  const truth = jacobi(universe.covariance);
  const sample = jacobi(estimate.sample);
  const shrunk = jacobi(estimate.shrunk);
  if (truth === null || sample === null || shrunk === null) throw new Error('Jacobi did not converge');

  console.log(`N = ${String(assets)}, T = ${String(periods)}, delta* = ${estimate.delta.toFixed(3)}`);
  console.log(['k', 'true', 'sample', 'shrunk'].map((c) => c.padStart(10)).join(''));
  truth.values.forEach((value, k) => {
    console.log(
      [String(k + 1), value.toFixed(5), (sample.values[k] ?? 0).toFixed(5), (shrunk.values[k] ?? 0).toFixed(5)]
        .map((c) => c.padStart(10))
        .join(''),
    );
  });
  const ratio = (values: readonly number[]) => (values[0] ?? 0) / (values.at(-1) ?? 1);
  console.log(
    `largest / smallest: true ${ratio(truth.values).toFixed(0)}, sample ${ratio(sample.values).toFixed(0)}, shrunk ${ratio(shrunk.values).toFixed(0)}; Jacobi sweeps ${String(sample.sweeps)}\n`,
  );
}
