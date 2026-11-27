import { cholesky, makeNormal, makeRandom } from './random';
import type { Matrix } from './types';

/**
 * Cok degiskenli normal orneklem: `T` satir, her satir `μ + L·z`.
 *
 * Tohumlu PRNG (PRD 11 §10); `Math.random` yok. `L`, Σ'nin Cholesky
 * carpani; Σ pozitif tanimli degilse hata, cunku evren hep pozitif tanimli
 * kuruluyor (faktor modeli) ve baska bir durum programlama hatasi.
 */
export function drawSample(
  means: readonly number[],
  covariance: Matrix,
  periods: number,
  seed: number,
): number[][] {
  const lower = cholesky(covariance);
  if (lower === null) throw new Error('drawSample: Σ pozitif tanimli degil');
  const normal = makeNormal(makeRandom(seed));
  const n = means.length;
  const rows: number[][] = [];
  for (let t = 0; t < periods; t += 1) {
    const z = Array.from({ length: n }, () => normal());
    const row = new Array<number>(n);
    for (let i = 0; i < n; i += 1) {
      let total = means[i] ?? 0;
      const li = lower[i];
      for (let k = 0; k <= i; k += 1) total += (li?.[k] ?? 0) * (z[k] ?? 0);
      row[i] = total;
    }
    rows.push(row);
  }
  return rows;
}
