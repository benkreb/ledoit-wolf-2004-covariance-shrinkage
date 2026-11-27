/**
 * PRD 11 §4 — public API.
 *
 * Dogrusal sistem cozucu, PRNG ve Cholesky `markowitz-1952`'den PAYLASILIYOR
 * (plan 11 D7); o klasor okunuyor, degistirilmiyor. Repo cikarildiginda
 * kopyalanacak.
 */
export {
  MAX_CORRELATION,
  MIN_ASSETS,
  SECTORS,
  buildUniverse,
  correlations,
  sectorOf,
} from './universe';
export { drawSample } from './sampling';
export { demean, sampleCovariance, sampleMeans } from './sample';
export { constantCorrelation } from './target';
export { blend, frobenius2, oracleDelta, shrinkage } from './shrinkage';
export { MAX_SWEEPS, TOLERANCE, jacobi } from './eigen';
export { SINGULAR, conditionFromEigenvalues, conditionNumber } from './condition';
export { meanVariance, minimumVariance } from './optimize';
export {
  dispersion,
  runConditionSweep,
  runWeightScatter,
  type ConditionParams,
  type ConditionPoint,
  type ConditionResult,
  type WeightParams,
  type WeightResult,
} from './sweep';
export type { Eigen, Matrix, Shrinkage, Universe, UniverseParams } from './types';
