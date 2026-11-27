import type { Eigen, Matrix } from './types';

/**
 * PRD 11 §4 — simetrik matris icin klasik Jacobi ozdeger ayrisimi.
 *
 * Her adimda en buyuk kosegen disi eleman degil, dongusel sirayla butun
 * ciftler donduruluyor (cyclic Jacobi); kucuk matrislerde (N ≤ 60) yeterli
 * ve bagimlilik gerektirmiyor. Bir tur (sweep) butun i < j ciftlerinden
 * gecis.
 *
 * Durma kosulu: kosegen disi elemanlarin karelerinin toplami, matrisin
 * Frobenius normunun karesinin `TOLERANCE²` katinin altina inince. `MAX_SWEEPS`
 * icinde inmezse hesap REDDEDILIYOR (`null`); kismi sonuc dondurulmuyor
 * (PRD §4.1).
 */
export const TOLERANCE = 1e-14;
export const MAX_SWEEPS = 60;

export function jacobi(matrix: Matrix): Eigen | null {
  const n = matrix.length;
  const a = matrix.map((row) => [...row]);
  const v: number[][] = Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)),
  );
  let norm = 0;
  for (const row of a) for (const value of row) norm += value * value;
  // Sonlu olmayan girdi: NaN karsilastirmalari hep yanlis doner ve dongu
  // hic girilmeden "yakinsadi" denirdi. Reddet.
  if (!Number.isFinite(norm)) return null;
  const limit = norm * TOLERANCE * TOLERANCE;

  const offDiagonal = () => {
    let total = 0;
    for (let i = 0; i < n; i += 1) {
      for (let j = i + 1; j < n; j += 1) total += 2 * (a[i]?.[j] ?? 0) ** 2;
    }
    return total;
  };

  let sweeps = 0;
  while (offDiagonal() > limit) {
    if (sweeps >= MAX_SWEEPS) return null;
    sweeps += 1;
    for (let p = 0; p < n - 1; p += 1) {
      for (let q = p + 1; q < n; q += 1) {
        const apq = a[p]?.[q] ?? 0;
        if (apq === 0) continue;
        const app = a[p]?.[p] ?? 0;
        const aqq = a[q]?.[q] ?? 0;
        // Donme acisi: tan θ, kucuk kok (sayisal kararlilik).
        const theta = (aqq - app) / (2 * apq);
        const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1);
        const s = t * c;

        for (let k = 0; k < n; k += 1) {
          const akp = a[k]?.[p] ?? 0;
          const akq = a[k]?.[q] ?? 0;
          const rowK = a[k];
          if (rowK === undefined) continue;
          rowK[p] = c * akp - s * akq;
          rowK[q] = s * akp + c * akq;
        }
        const rowP = a[p];
        const rowQ = a[q];
        if (rowP === undefined || rowQ === undefined) continue;
        for (let k = 0; k < n; k += 1) {
          const apk = rowP[k] ?? 0;
          const aqk = rowQ[k] ?? 0;
          rowP[k] = c * apk - s * aqk;
          rowQ[k] = s * apk + c * aqk;
        }
        for (let k = 0; k < n; k += 1) {
          const vk = v[k];
          if (vk === undefined) continue;
          const vkp = vk[p] ?? 0;
          const vkq = vk[q] ?? 0;
          vk[p] = c * vkp - s * vkq;
          vk[q] = s * vkp + c * vkq;
        }
      }
    }
  }

  const order = Array.from({ length: n }, (_, i) => i).sort(
    (i, j) => (a[j]?.[j] ?? 0) - (a[i]?.[i] ?? 0),
  );
  return {
    values: order.map((i) => a[i]?.[i] ?? 0),
    vectors: order.map((i) => v.map((row) => row[i] ?? 0)),
    sweeps,
  };
}
