import type { Matrix } from './types';

/**
 * Ornek ortalama ve ornek kovaryans matrisi.
 *
 * Bolen `T`, `T − 1` degil: makalenin kendi tanimi (Ledoit-Wolf 2004, ek).
 * Ortalamasi cikarilmis veride S'nin rangi en fazla `T − 1`; bu yuzden
 * `N ≥ T` oldugunda S tekil (PRD 11 §4.1, plan 11 §2.1).
 */

export function sampleMeans(returns: Matrix): number[] {
  const periods = returns.length;
  const n = returns[0]?.length ?? 0;
  const means = new Array<number>(n).fill(0);
  for (const row of returns) {
    for (let i = 0; i < n; i += 1) means[i] = (means[i] ?? 0) + (row[i] ?? 0) / periods;
  }
  return means;
}

/** Ortalamasi cikarilmis veri, `Y = X − 1·x̄ᵀ`. */
export function demean(returns: Matrix): number[][] {
  const means = sampleMeans(returns);
  return returns.map((row) => row.map((value, i) => value - (means[i] ?? 0)));
}

/** `S = YᵀY / T`. */
export function sampleCovariance(returns: Matrix): number[][] {
  const y = demean(returns);
  const periods = returns.length;
  const n = returns[0]?.length ?? 0;
  const s = Array.from({ length: n }, () => new Array<number>(n).fill(0));
  for (const row of y) {
    for (let i = 0; i < n; i += 1) {
      const yi = row[i] ?? 0;
      const si = s[i];
      if (si === undefined) continue;
      for (let j = i; j < n; j += 1) si[j] = (si[j] ?? 0) + (yi * (row[j] ?? 0)) / periods;
    }
  }
  for (let i = 0; i < n; i += 1) {
    for (let j = 0; j < i; j += 1) {
      const row = s[i];
      if (row !== undefined) row[j] = s[j]?.[i] ?? 0;
    }
  }
  return s;
}
