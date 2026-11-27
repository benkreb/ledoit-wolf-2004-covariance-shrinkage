import type { Matrix } from './types';

/**
 * PRD 11 §2 — sabit korelasyon hedefi.
 *
 *   Fᵢᵢ = sᵢᵢ
 *   Fᵢⱼ = r̄ √(sᵢᵢ sⱼⱼ),   r̄ = ornek korelasyonlarin ortalamasi
 *
 * Varyanslar oldugu gibi korunuyor; butun ciftlere tek bir korelasyon
 * veriliyor. N(N+1)/2 parametre yerine N + 1.
 */
export function constantCorrelation(sample: Matrix): {
  target: number[][];
  meanCorrelation: number;
} {
  const n = sample.length;
  const sd = sample.map((row, i) => Math.sqrt(row[i] ?? 0));
  let total = 0;
  for (let i = 0; i < n; i += 1) {
    for (let j = i + 1; j < n; j += 1) {
      total += (sample[i]?.[j] ?? 0) / ((sd[i] ?? 1) * (sd[j] ?? 1));
    }
  }
  const meanCorrelation = n > 1 ? total / ((n * (n - 1)) / 2) : 0;
  const target = sample.map((row, i) =>
    row.map((value, j) => (i === j ? value : meanCorrelation * (sd[i] ?? 0) * (sd[j] ?? 0))),
  );
  return { target, meanCorrelation };
}
