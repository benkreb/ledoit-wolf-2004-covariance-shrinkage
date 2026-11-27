import type { Universe, UniverseParams } from './types';

/**
 * Plan 11 D2 — gercek evren.
 *
 * Volatiliteler %15'ten %35'e esit aralikli, beklenen getiriler
 * volatiliteyle birlikte %6'dan %14'e. Varliklar sirayla uc sektore
 * dagitiliyor (0, 1, 2, 0, 1, 2, ...). Korelasyon:
 *
 *   farkli sektor:  ρₐ = ρ / 2
 *   ayni sektor:    ρ_w, ortalama korelasyon tam olarak ρ olacak sekilde
 *
 * ILK DENEME BOYLE DEGILDI. Korelasyonlar tek faktorlu bir modelden,
 * birbirine yakin paylarla geliyordu; gercek Σ neredeyse sabit korelasyonlu
 * oldu ve hedef F gercegin kendisine dondu. δ* 200 orneklemin 150'den
 * fazlasinda 1'e kirpildi ve Figur 3'un U egrisi tek yonlu bir egime
 * indi (plan 11 §2.2). Sektor yapisi hedefin yakalayamadigi bir yapi;
 * shrinkage'in yanliligi boylece gorunur oluyor.
 *
 * Blok-esit korelasyon matrisi, `ρₐ ≥ 0` ve `ρ_w < 1` oldugu surece pozitif
 * tanimli. ρ_w kucuk N'de buyuyor: ayni sektordeki ciftlerin payi azaldikca
 * ortalamayi tutmak icin daha yuksek olmasi gerekiyor. N = 6'da ρ = 0,4 icin
 * ρ_w = 1,2 cikti ve Cholesky reddetti (plan 11 §2.2). N en az 10, ρ en fazla
 * 0,4; en kotu durumda (N = 10) ρ_w = 0,95.
 */
export const SECTORS = 3;
export const MIN_ASSETS = 10;
export const MAX_CORRELATION = 0.4;

export function sectorOf(asset: number): number {
  return asset % SECTORS;
}

/** Ayni sektordeki ciftlerin butun ciftlere orani. */
function sameSectorShare(assets: number): number {
  const sizes = Array.from(
    { length: SECTORS },
    (_, k) => Array.from({ length: assets }, (_, i) => i).filter((i) => sectorOf(i) === k).length,
  );
  const same = sizes.reduce((sum, m) => sum + (m * (m - 1)) / 2, 0);
  return same / ((assets * (assets - 1)) / 2);
}

export function correlations(
  assets: number,
  correlation: number,
): { within: number; across: number } {
  const across = correlation / 2;
  const share = sameSectorShare(assets);
  const within = share === 0 ? across : (correlation - (1 - share) * across) / share;
  return { within, across };
}

export function buildUniverse(params: UniverseParams): Universe {
  const { assets, correlation } = params;
  if (!Number.isInteger(assets) || assets < MIN_ASSETS) {
    throw new Error(`buildUniverse: varlik sayisi en az ${String(MIN_ASSETS)} olmali`);
  }
  if (correlation < 0 || correlation > MAX_CORRELATION) {
    throw new Error(
      `buildUniverse: ortalama korelasyon 0–${String(MAX_CORRELATION)} araliginda olmali`,
    );
  }

  const { within, across } = correlations(assets, correlation);
  if (within >= 1) throw new Error(`buildUniverse: sektor ici korelasyon ${String(within)} ≥ 1`);
  const volatilities = Array.from({ length: assets }, (_, i) => 0.15 + (0.2 * i) / (assets - 1));
  const means = volatilities.map((sigma) => 0.06 + (0.08 * (sigma - 0.15)) / 0.2);
  const covariance = volatilities.map((si, i) =>
    volatilities.map((sj, j) => {
      if (i === j) return si * si;
      return si * sj * (sectorOf(i) === sectorOf(j) ? within : across);
    }),
  );

  return { params, volatilities, means, within, across, covariance };
}
