/**
 * PRD 11 §4 — Ledoit & Wolf (2004) hesap katmaninin ortak tipleri.
 *
 * SAF TypeScript; React, DOM ve worker kablolamasi yok. Is bittiginde bu
 * klasor repo'ya kopyalanacak (PRD 03 §9). Getiriler yillik, ondalik.
 */

export type Matrix = readonly (readonly number[])[];

export interface UniverseParams {
  /** Varlik sayisi N. */
  assets: number;
  /** Gercek korelasyonlarin ortalamasi. */
  correlation: number;
}

/**
 * Gercek evren: uc sektorlu, blok-esit korelasyonlu (plan 11 D2). Gercek Σ
 * sabit korelasyonlu DEGIL; hedef F gercegin kendisi olmuyor.
 */
export interface Universe {
  params: UniverseParams;
  volatilities: number[];
  means: number[];
  /** Ayni sektordeki ciftlerin korelasyonu. */
  within: number;
  /** Farkli sektordeki ciftlerin korelasyonu. */
  across: number;
  covariance: number[][];
}

/** PRD 11 §2 — shrinkage tahmincisinin butun parcalari. */
export interface Shrinkage {
  sample: number[][];
  target: number[][];
  /** Ornek korelasyonlarin ortalamasi r̄. */
  meanCorrelation: number;
  /** π̂: ornek matrisin elemanlarinin asimptotik varyanslarinin toplami. */
  pi: number;
  /** ρ̂: hedef ile ornek arasindaki asimptotik kovaryanslarin toplami. */
  rho: number;
  /** γ̂: hedefin ornekten uzakliginin karesi, ‖F − S‖². */
  gamma: number;
  /** κ̂/T, kirpilmadan. */
  raw: number;
  /** [0, 1]'e kirpilmis yogunluk δ* (PRD §4.1). */
  delta: number;
  /** Kirpma oldu mu, hangi taraftan. */
  clipped: 'low' | 'high' | null;
  shrunk: number[][];
}

export interface Eigen {
  /** Buyukten kucuge. */
  values: number[];
  /** `vectors[k]`, `values[k]`'nin birim ozvektoru. */
  vectors: number[][];
  sweeps: number;
}
