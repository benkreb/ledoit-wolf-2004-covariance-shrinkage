import { conditionFromEigenvalues } from './condition';
import { jacobi } from './eigen';
import { meanVariance, minimumVariance } from './optimize';
import { drawSample } from './sampling';
import { shrinkage } from './shrinkage';
import { buildUniverse } from './universe';

/**
 * PRD 11 §3.1 ve §3.4 — Figur 1 ile Figur 4'un taramalari.
 *
 * Generator: her adimda o ana kadarki sonucu veriyor. Saf katman
 * `postMessage` bilmiyor; worker sarmaliyor (Michaud, Chopra-Ziemba ile ayni
 * desen). Figurlerin senkron butcesi 16ms; iki tarama da onu asiyor
 * (plan 11 §2.4).
 */

export interface ConditionParams {
  assets: number;
  correlation: number;
  /** Taranacak N/T oranlari. */
  ratios: readonly number[];
  /** Kac bagimsiz orneklemin ortalamasi alinacak. */
  draws: number;
  seed: number;
}

export interface ConditionPoint {
  ratio: number;
  periods: number;
  /** `N ≥ T`: ornek matrisin tersi yok (PRD §3.1). */
  singular: boolean;
  /**
   * Kosul sayilari, cekilisler uzerinden GEOMETRIK ortalama (log eksende
   * okunuyor). Tekilde `Infinity`; Jacobi yakinsamazsa `null`.
   */
  sample: number | null;
  shrunk: number | null;
  /** En kucuk varyansli portfoyde en buyuk |agirlik|, ortalama; tekilde `null`. */
  sampleWeight: number | null;
  shrunkWeight: number | null;
  delta: number;
}

export interface ConditionResult {
  points: ConditionPoint[];
  completed: number;
  total: number;
}

const maxAbs = (weights: readonly number[] | null): number | null =>
  weights === null ? null : Math.max(...weights.map(Math.abs));

interface Accumulator {
  logSample: number;
  logShrunk: number;
  sampleWeight: number;
  shrunkWeight: number;
  delta: number;
  failed: boolean;
}

/**
 * N sabit, T = N / oran. Her cekilis icin orneklemler IC ICE: en uzun
 * orneklem bir kez cekiliyor ve her nokta onun ilk T satirini kullaniyor.
 * Boylece egri noktadan noktaya bagimsiz gurultu tasimiyor; oran
 * degistikce yalnizca veri miktari degisiyor. Bir cekilisin egrisi yine de
 * puruzlu (plan 11 §2.4); `draws` cekilisin ortalamasi aliniyor ve her
 * cekilisten sonra o ana kadarki ortalama veriliyor.
 */
export function* runConditionSweep(params: ConditionParams): Generator<ConditionResult> {
  const { assets, correlation, ratios, draws, seed } = params;
  const universe = buildUniverse({ assets, correlation });
  const lengths = ratios.map((ratio) => Math.max(2, Math.round(assets / ratio)));
  const longest = Math.max(...lengths);
  const sums: Accumulator[] = ratios.map(() => ({
    logSample: 0,
    logShrunk: 0,
    sampleWeight: 0,
    shrunkWeight: 0,
    delta: 0,
    failed: false,
  }));

  const total = draws * ratios.length;
  yield { points: [], completed: 0, total };
  for (let draw = 0; draw < draws; draw += 1) {
    const rows = drawSample(universe.means, universe.covariance, longest, seed + draw);
    for (const [index, periods] of lengths.entries()) {
      const sum = sums[index];
      if (sum === undefined) continue;
      const result = shrinkage(rows.slice(0, periods));
      const sampleEigen = jacobi(result.sample);
      const shrunkEigen = jacobi(result.shrunk);
      if (sampleEigen === null || shrunkEigen === null) {
        sum.failed = true;
        continue;
      }
      const sample = conditionFromEigenvalues(sampleEigen.values);
      const shrunk = conditionFromEigenvalues(shrunkEigen.values);
      sum.logSample += Math.log(sample);
      sum.logShrunk += Math.log(shrunk);
      sum.sampleWeight += Number.isFinite(sample)
        ? (maxAbs(minimumVariance(result.sample)) ?? Number.NaN)
        : Number.NaN;
      sum.shrunkWeight += Number.isFinite(shrunk)
        ? (maxAbs(minimumVariance(result.shrunk)) ?? Number.NaN)
        : Number.NaN;
      sum.delta += result.delta;
    }
    const done = draw + 1;
    const points = ratios.map((ratio, index): ConditionPoint => {
      const sum = sums[index];
      const periods = lengths[index] ?? 2;
      const singular = assets >= periods;
      if (sum === undefined || sum.failed) {
        return {
          ratio,
          periods,
          singular,
          sample: null,
          shrunk: null,
          sampleWeight: null,
          shrunkWeight: null,
          delta: Number.NaN,
        };
      }
      const sampleWeight = sum.sampleWeight / done;
      const shrunkWeight = sum.shrunkWeight / done;
      return {
        ratio,
        periods,
        singular,
        sample: Math.exp(sum.logSample / done),
        shrunk: Math.exp(sum.logShrunk / done),
        sampleWeight: Number.isFinite(sampleWeight) ? sampleWeight : null,
        shrunkWeight: Number.isFinite(shrunkWeight) ? shrunkWeight : null,
        delta: sum.delta / done,
      };
    });
    yield { points, completed: done * ratios.length, total };
  }
}

export interface WeightParams {
  assets: number;
  correlation: number;
  periods: number;
  draws: number;
  riskAversion: number;
  seed: number;
}

export interface WeightResult {
  /** Gercek μ ve Σ ile agirliklar: savrulmanin olculecegi referans. */
  truth: number[];
  /** Cekilis basina, ornek S ile; tekilde bos. */
  sample: number[][];
  /** Cekilis basina, shrinkage'li Σ ile. */
  shrunk: number[][];
  singular: boolean;
  completed: number;
  total: number;
}

/**
 * PRD 11 §3.4 — Michaud'un savrulma figurunun shrinkage'li hali. Her
 * cekiliste μ ORNEKLEMDEN; yalnizca Σ'nin tahmini degisiyor.
 */
export function* runWeightScatter(params: WeightParams): Generator<WeightResult> {
  const { assets, correlation, periods, draws, riskAversion, seed } = params;
  const universe = buildUniverse({ assets, correlation });
  const truth = meanVariance(universe.covariance, universe.means, riskAversion) ?? [];
  const singular = assets >= periods;
  const sample: number[][] = [];
  const shrunk: number[][] = [];

  yield { truth, sample: [], shrunk: [], singular, completed: 0, total: draws };
  for (let k = 0; k < draws; k += 1) {
    const rows = drawSample(universe.means, universe.covariance, periods, seed + k);
    const result = shrinkage(rows);
    const means =
      rows[0]?.map((_, i) => rows.reduce((sum, row) => sum + (row[i] ?? 0), 0) / periods) ?? [];
    if (!singular) {
      const weights = meanVariance(result.sample, means, riskAversion);
      if (weights !== null) sample.push(weights);
    }
    const weights = meanVariance(result.shrunk, means, riskAversion);
    if (weights !== null) shrunk.push(weights);
    yield {
      truth,
      sample: [...sample],
      shrunk: [...shrunk],
      singular,
      completed: k + 1,
      total: draws,
    };
  }
}

/** Varlik basina agirliklarin standart sapmasi, varliklar uzerinden ortalama. */
export function dispersion(weights: readonly (readonly number[])[]): number {
  const draws = weights.length;
  const n = weights[0]?.length ?? 0;
  if (draws < 2 || n === 0) return Number.NaN;
  let total = 0;
  for (let i = 0; i < n; i += 1) {
    const column = weights.map((row) => row[i] ?? 0);
    const mean = column.reduce((sum, value) => sum + value, 0) / draws;
    const variance = column.reduce((sum, value) => sum + (value - mean) ** 2, 0) / (draws - 1);
    total += Math.sqrt(variance);
  }
  return total / n;
}
