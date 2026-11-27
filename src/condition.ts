import { jacobi } from './eigen';
import type { Matrix } from './types';

/**
 * 2-norm kosul sayisi, simetrik pozitif yari tanimli bir matris icin:
 * `λmax / λmin`.
 *
 * TEKILLIK BEKLENEN BIR DURUM (PRD 11 §4.1). `N ≥ T` oldugunda ornek matrisin
 * en az `N − T + 1` ozdegeri tam olarak sifir; kayan noktada ise 10⁻¹⁷
 * mertebesinde kucuk, isareti rastgele sayilar cikiyor. Bunlar sifirdan
 * ayirt edilemiyor: `λmin ≤ SINGULAR · λmax` ise matris tekil sayiliyor ve
 * kosul sayisi `Infinity`.
 *
 * Esik 1e-12: gercekten tekil olmayan matrislerde (N < T) olculen en kucuk
 * oran 10⁻⁴'un altina inmedi (plan 11 §2.1); tekil matrislerde 10⁻¹⁵'in
 * ustune cikmadi. Arada on bir basamak var.
 */
export const SINGULAR = 1e-12;

export function conditionNumber(matrix: Matrix): number | null {
  const eigen = jacobi(matrix);
  if (eigen === null) return null;
  return conditionFromEigenvalues(eigen.values);
}

export function conditionFromEigenvalues(values: readonly number[]): number {
  const largest = values[0] ?? 0;
  const smallest = values.at(-1) ?? 0;
  if (largest <= 0) return Number.POSITIVE_INFINITY;
  if (smallest <= SINGULAR * largest) return Number.POSITIVE_INFINITY;
  return largest / smallest;
}
