import { demean, sampleCovariance } from './sample';
import { constantCorrelation } from './target';
import type { Matrix, Shrinkage } from './types';

/**
 * PRD 11 §2 — optimal shrinkage yogunlugu, makalenin ekindeki tahmincilerle.
 *
 *   Σ̂ = δ F + (1 − δ) S,   δ* = max(0, min(1, κ̂ / T)),   κ̂ = (π̂ − ρ̂) / γ̂
 *
 * Y ortalamasi cikarilmis veri (T × N), S = YᵀY / T:
 *
 *   πᵢⱼ     = (1/T) Σₜ (yₜᵢ yₜⱼ − sᵢⱼ)²
 *   ϑᵢᵢ,ᵢⱼ  = (1/T) Σₜ (yₜᵢ² − sᵢᵢ)(yₜᵢ yₜⱼ − sᵢⱼ)
 *   π̂       = Σᵢⱼ πᵢⱼ
 *   ρ̂       = Σᵢ πᵢᵢ + Σᵢ≠ⱼ (r̄/2) [√(sⱼⱼ/sᵢᵢ) ϑᵢᵢ,ᵢⱼ + √(sᵢᵢ/sⱼⱼ) ϑⱼⱼ,ᵢⱼ]
 *   γ̂       = ‖F − S‖²
 *
 * Formul teoride [0, 1] disina cikabilir; makalenin onerdigi gibi kirpiliyor
 * ve kirpma sonucta isaretleniyor (PRD §4.1). Sayfa π̂, ρ̂, γ̂'nin
 * turetmesini vermiyor (PRD §8); repo ve makale veriyor.
 */
export function shrinkage(returns: Matrix): Shrinkage {
  const periods = returns.length;
  const y = demean(returns);
  const sample = sampleCovariance(returns);
  const { target, meanCorrelation } = constantCorrelation(sample);
  const n = sample.length;

  // πᵢⱼ ve ϑᵢᵢ,ᵢⱼ; ikisi de her cift icin T uzunlugunda bir toplam.
  const piMatrix = Array.from({ length: n }, () => new Array<number>(n).fill(0));
  const theta = Array.from({ length: n }, () => new Array<number>(n).fill(0)); // ϑᵢᵢ,ᵢⱼ
  for (const row of y) {
    for (let i = 0; i < n; i += 1) {
      const yi = row[i] ?? 0;
      const sii = sample[i]?.[i] ?? 0;
      const square = yi * yi - sii;
      const pRow = piMatrix[i];
      const tRow = theta[i];
      if (pRow === undefined || tRow === undefined) continue;
      for (let j = 0; j < n; j += 1) {
        const cross = yi * (row[j] ?? 0) - (sample[i]?.[j] ?? 0);
        pRow[j] = (pRow[j] ?? 0) + (cross * cross) / periods;
        tRow[j] = (tRow[j] ?? 0) + (square * cross) / periods;
      }
    }
  }

  let pi = 0;
  let rho = 0;
  let gamma = 0;
  for (let i = 0; i < n; i += 1) {
    const sii = sample[i]?.[i] ?? 0;
    for (let j = 0; j < n; j += 1) {
      pi += piMatrix[i]?.[j] ?? 0;
      const gap = (target[i]?.[j] ?? 0) - (sample[i]?.[j] ?? 0);
      gamma += gap * gap;
      if (i === j) {
        rho += piMatrix[i]?.[i] ?? 0;
      } else {
        const sjj = sample[j]?.[j] ?? 0;
        rho +=
          (meanCorrelation / 2) *
          (Math.sqrt(sjj / sii) * (theta[i]?.[j] ?? 0) +
            Math.sqrt(sii / sjj) * (theta[j]?.[i] ?? 0));
      }
    }
  }

  const raw = gamma === 0 ? 1 : (pi - rho) / gamma / periods;
  const delta = Math.min(1, Math.max(0, raw));
  const clipped = raw < 0 ? 'low' : raw > 1 ? 'high' : null;

  return {
    sample,
    target,
    meanCorrelation,
    pi,
    rho,
    gamma,
    raw,
    delta,
    clipped,
    shrunk: blend(sample, target, delta),
  };
}

/** `δ F + (1 − δ) S` */
export function blend(sample: Matrix, target: Matrix, delta: number): number[][] {
  return sample.map((row, i) =>
    row.map((value, j) => delta * (target[i]?.[j] ?? 0) + (1 - delta) * value),
  );
}

/** Frobenius normunun karesi, `‖A − B‖²`. */
export function frobenius2(a: Matrix, b: Matrix): number {
  let total = 0;
  for (let i = 0; i < a.length; i += 1) {
    const ai = a[i] ?? [];
    for (let j = 0; j < ai.length; j += 1) {
      const gap = (ai[j] ?? 0) - (b[i]?.[j] ?? 0);
      total += gap * gap;
    }
  }
  return total;
}

/**
 * Gercek Σ biliniyorsa en iyi yogunluk: `‖S + δ(F − S) − Σ‖²` δ'da ikinci
 * derece, minimumu kapali formda. Pratikte Σ bilinmiyor; bu deger yalnizca
 * δ*'in ne kadar iyi tahmin ettigini olcmek icin (PRD §3.3, plan 11 §2.3).
 */
export function oracleDelta(sample: Matrix, target: Matrix, truth: Matrix): number {
  let numerator = 0;
  let denominator = 0;
  for (let i = 0; i < sample.length; i += 1) {
    for (let j = 0; j < sample.length; j += 1) {
      const s = sample[i]?.[j] ?? 0;
      const step = (target[i]?.[j] ?? 0) - s;
      numerator += ((truth[i]?.[j] ?? 0) - s) * step;
      denominator += step * step;
    }
  }
  return denominator === 0 ? 0 : Math.min(1, Math.max(0, numerator / denominator));
}
