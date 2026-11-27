import { solve } from './linalg';
import type { Matrix } from './types';

/**
 * Ortalama-varyans optimizasyonu, butce kisitli, aciga satisa acik.
 *
 *   max μᵀw − (λ/2) wᵀΣw,   1ᵀw = 1
 *   w = Σ⁻¹1 / (1ᵀΣ⁻¹1) + (1/λ) [Σ⁻¹μ − (1ᵀΣ⁻¹μ / 1ᵀΣ⁻¹1) Σ⁻¹1]
 *
 * Michaud sayfasinin optimizer'iyla ayni kurulum (plan 07 D1); Figur 4 o
 * figurun shrinkage'li hali (PRD 11 §3.4). Ilk terim en kucuk varyansli
 * portfoy; Figur 1 yalnizca onu kullaniyor, cunku μ'ye ihtiyaci yok ve
 * Σ'nin etkisini tek basina gosteriyor (plan 11 D4).
 *
 * Tekil Σ'da `null`. Cagiran, tekilligi once kosul sayisiyla eler: kayan
 * noktada tekil bir matrisin pivotlari tam sifir cikmayabilir ve cozucu
 * anlamsiz buyuklukte bir sonuc dondurebilir.
 */
export function minimumVariance(covariance: Matrix): number[] | null {
  const ones = covariance.map(() => 1);
  const x = solve(covariance, ones);
  if (x === null) return null;
  const total = x.reduce((sum, value) => sum + value, 0);
  return x.map((value) => value / total);
}

export function meanVariance(
  covariance: Matrix,
  means: readonly number[],
  riskAversion: number,
): number[] | null {
  const ones = covariance.map(() => 1);
  const a = solve(covariance, ones);
  const b = solve(covariance, means);
  if (a === null || b === null) return null;
  const sumA = a.reduce((sum, value) => sum + value, 0);
  const sumB = b.reduce((sum, value) => sum + value, 0);
  return a.map((value, i) => value / sumA + ((b[i] ?? 0) - (sumB / sumA) * value) / riskAversion);
}
