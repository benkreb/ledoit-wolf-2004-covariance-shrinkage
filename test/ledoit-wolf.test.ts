import fc from 'fast-check';
import { describe, expect, it } from 'vitest';
import { cholesky } from '../src/random';
import {
  blend,
  buildUniverse,
  conditionNumber,
  dispersion,
  drawSample,
  frobenius2,
  jacobi,
  meanVariance,
  minimumVariance,
  runConditionSweep,
  runWeightScatter,
  sampleCovariance,
  shrinkage,
} from '../src/index';

/**
 * PRD 11 §5 — DOGRULAMA, ve plan 11'in olcumleri.
 *
 *   1. δ = 0'da tam olarak S, δ = 1'de tam olarak F.
 *   2. Shrinkage'li matris pozitif tanimli, S tekil olsa bile.
 *   3. δ*'in kaybi, gercek Σ'yi bilen en iyi sabit δ'nin kaybina yakin.
 *   4. Jacobi: Av = λv ve iz.
 *   5. Kosul sayisi bilinen matrislerde dogru.
 *
 * Ek olarak π̂, ρ̂, γ̂ makalenin ekindeki tanimlarla, ayri ve kaba bir
 * uygulamaya karsi.
 */

const last = <T>(generator: Generator<T>): T => {
  let value: T | undefined;
  for (const item of generator) value = item;
  if (value === undefined) throw new Error('bos generator');
  return value;
};

const setupArb = fc.record({
  assets: fc.integer({ min: 10, max: 24 }),
  periods: fc.integer({ min: 5, max: 120 }),
  correlation: fc.double({ min: 0, max: 0.4, noNaN: true }),
  seed: fc.integer({ min: 1, max: 1_000_000 }),
});

const estimate = (input: {
  assets: number;
  periods: number;
  correlation: number;
  seed: number;
}) => {
  const universe = buildUniverse({ assets: input.assets, correlation: input.correlation });
  const rows = drawSample(universe.means, universe.covariance, input.periods, input.seed);
  return { universe, rows, result: shrinkage(rows) };
};

describe('§5 birincil — uc durumlar', () => {
  it('δ = 0 tam olarak S, δ = 1 tam olarak F (property)', () => {
    fc.assert(
      fc.property(setupArb, (input) => {
        const { result } = estimate(input);
        expect(blend(result.sample, result.target, 0)).toEqual(result.sample);
        expect(blend(result.sample, result.target, 1)).toEqual(result.target);
      }),
      { numRuns: 60 },
    );
  });

  it('F kosegeni S kosegeniyle ayni, kosegen disi tek bir korelasyon', () => {
    const { result } = estimate({ assets: 12, periods: 50, correlation: 0.25, seed: 3 });
    for (let i = 0; i < 12; i += 1) {
      expect(result.target[i]?.[i]).toBe(result.sample[i]?.[i]);
      for (let j = 0; j < 12; j += 1) {
        if (i === j) continue;
        const r =
          (result.target[i]?.[j] ?? 0) /
          Math.sqrt((result.sample[i]?.[i] ?? 0) * (result.sample[j]?.[j] ?? 0));
        expect(r).toBeCloseTo(result.meanCorrelation, 12);
      }
    }
  });
});

describe('§5 ikincil — pozitif tanimlilik', () => {
  it('N ≥ T iken S tekil, shrinkage’li matris pozitif tanimli (property)', () => {
    fc.assert(
      fc.property(
        fc.integer({ min: 10, max: 24 }),
        fc.integer({ min: 3, max: 10 }),
        fc.double({ min: 0, max: 0.4, noNaN: true }),
        fc.integer({ min: 1, max: 1_000_000 }),
        (assets, periods, correlation, seed) => {
          const { result } = estimate({ assets, periods, correlation, seed });
          expect(conditionNumber(result.sample)).toBe(Number.POSITIVE_INFINITY);
          expect(result.delta).toBeGreaterThan(0);
          expect(cholesky(result.shrunk)).not.toBeNull();
          expect(Number.isFinite(conditionNumber(result.shrunk) ?? Infinity)).toBe(true);
        },
      ),
      { numRuns: 60 },
    );
  });

  it('her δ ∈ (0, 1] icin pozitif tanimli (property)', () => {
    fc.assert(
      fc.property(setupArb, fc.double({ min: 0.01, max: 1, noNaN: true }), (input, delta) => {
        const { result } = estimate(input);
        expect(cholesky(blend(result.sample, result.target, delta))).not.toBeNull();
      }),
      { numRuns: 60 },
    );
  });
});

describe('§5 ucuncu — δ* en iyi sabit δ’ya yakin', () => {
  /*
    Plan 11 §2.3: formul BEKLENEN kaybi hedefliyor. Gercek Σ biliniyorsa en
    iyi sabit δ kapali formda: δ_E = E⟨Σ − S, F − S⟩ / E‖F − S‖². δ* ile
    elde edilen ortalama kayip, δ_E'nin kaybini %10'dan fazla asmamali.
    36 ayarda olculen en kotu asim %8,8.
  */
  it.each([
    [20, 60, 0.25],
    [30, 30, 0.25],
    [10, 240, 0.1],
    [20, 30, 0.4],
  ])('N = %i, T = %i, ρ = %f', (assets, periods, correlation) => {
    const universe = buildUniverse({ assets, correlation });
    const results = Array.from({ length: 120 }, (_, k) =>
      shrinkage(drawSample(universe.means, universe.covariance, periods, 9000 + k)),
    );
    let numerator = 0;
    let denominator = 0;
    for (const r of results) {
      for (let i = 0; i < assets; i += 1) {
        for (let j = 0; j < assets; j += 1) {
          const step = (r.target[i]?.[j] ?? 0) - (r.sample[i]?.[j] ?? 0);
          numerator += ((universe.covariance[i]?.[j] ?? 0) - (r.sample[i]?.[j] ?? 0)) * step;
          denominator += step * step;
        }
      }
    }
    const best = Math.min(1, Math.max(0, numerator / denominator));
    const loss = (pick: (r: (typeof results)[number]) => number[][]) =>
      results.reduce((sum, r) => sum + frobenius2(pick(r), universe.covariance), 0);
    const withDelta = loss((r) => r.shrunk);
    const withBest = loss((r) => blend(r.sample, r.target, best));
    expect(withDelta / withBest - 1).toBeLessThan(0.1);
  });

  it('kirpma isaretleniyor: ham deger [0, 1] disindaysa', () => {
    // ρ = 0'da gercek Σ kosegen ve hedef neredeyse gercegin kendisi; κ/T sik sik 1'i asiyor.
    const universe = buildUniverse({ assets: 20, correlation: 0 });
    const clipped = Array.from({ length: 40 }, (_, k) =>
      shrinkage(drawSample(universe.means, universe.covariance, 60, 100 + k)),
    ).filter((r) => r.clipped === 'high');
    expect(clipped.length).toBeGreaterThan(0);
    for (const r of clipped) {
      expect(r.raw).toBeGreaterThan(1);
      expect(r.delta).toBe(1);
    }
  });
});

describe('π̂, ρ̂, γ̂ — makalenin ekine karsi kaba uygulama', () => {
  it('uc tahminci ayri bir uygulamayla ayni', () => {
    const { rows, result } = estimate({ assets: 10, periods: 25, correlation: 0.3, seed: 41 });
    const t = rows.length;
    const n = 10;
    const mean = Array.from({ length: n }, (_, i) => rows.reduce((s, r) => s + (r[i] ?? 0), 0) / t);
    const y = rows.map((r) => r.map((v, i) => v - (mean[i] ?? 0)));
    const s = (i: number, j: number) =>
      y.reduce((acc, r) => acc + (r[i] ?? 0) * (r[j] ?? 0), 0) / t;
    const r = (i: number, j: number) => s(i, j) / Math.sqrt(s(i, i) * s(j, j));
    let rbar = 0;
    for (let i = 0; i < n; i += 1) for (let j = i + 1; j < n; j += 1) rbar += r(i, j);
    rbar /= (n * (n - 1)) / 2;
    const piij = (i: number, j: number) =>
      y.reduce((acc, row) => acc + ((row[i] ?? 0) * (row[j] ?? 0) - s(i, j)) ** 2, 0) / t;
    const theta = (i: number, j: number) =>
      y.reduce(
        (acc, row) =>
          acc + ((row[i] ?? 0) ** 2 - s(i, i)) * ((row[i] ?? 0) * (row[j] ?? 0) - s(i, j)),
        0,
      ) / t;
    let pi = 0;
    let rho = 0;
    let gamma = 0;
    for (let i = 0; i < n; i += 1) {
      for (let j = 0; j < n; j += 1) {
        pi += piij(i, j);
        const f = i === j ? s(i, i) : rbar * Math.sqrt(s(i, i) * s(j, j));
        gamma += (f - s(i, j)) ** 2;
        rho +=
          i === j
            ? piij(i, i)
            : (rbar / 2) *
              (Math.sqrt(s(j, j) / s(i, i)) * theta(i, j) +
                Math.sqrt(s(i, i) / s(j, j)) * theta(j, i));
      }
    }
    expect(result.meanCorrelation).toBeCloseTo(rbar, 12);
    expect(result.pi / pi).toBeCloseTo(1, 10);
    expect(result.rho / rho).toBeCloseTo(1, 10);
    expect(result.gamma / gamma).toBeCloseTo(1, 10);
    expect(result.raw).toBeCloseTo((pi - rho) / gamma / t, 10);
  });

  it('ornek kovaryansta bolen T', () => {
    const rows = [
      [1, 2],
      [3, 0],
      [2, 4],
    ];
    // Ortalamalar (2, 2); sapmalar (−1, 0), (1, −2), (0, 2).
    expect(sampleCovariance(rows)).toEqual([
      [2 / 3, -2 / 3],
      [-2 / 3, 8 / 3],
    ]);
  });
});

describe('§5 dorduncu — Jacobi', () => {
  const symmetric = fc
    .integer({ min: 2, max: 14 })
    .chain((n) =>
      fc
        .array(fc.double({ min: -2, max: 2, noNaN: true }), { minLength: n * n, maxLength: n * n })
        .map((flat) =>
          Array.from({ length: n }, (_, i) =>
            Array.from(
              { length: n },
              (_, j) => ((flat[i * n + j] ?? 0) + (flat[j * n + i] ?? 0)) / 2,
            ),
          ),
        ),
    );

  it('Av = λv, iz = Σλ, ozvektorler birimdik (property)', () => {
    fc.assert(
      fc.property(symmetric, (a) => {
        const eigen = jacobi(a);
        expect(eigen).not.toBeNull();
        if (eigen === null) return;
        const n = a.length;
        let scale = 0;
        for (const row of a) for (const v of row) scale = Math.max(scale, Math.abs(v));
        eigen.values.forEach((lambda, k) => {
          const v = eigen.vectors[k] ?? [];
          for (let i = 0; i < n; i += 1) {
            const av = (a[i] ?? []).reduce((sum, x, j) => sum + x * (v[j] ?? 0), 0);
            expect(Math.abs(av - lambda * (v[i] ?? 0))).toBeLessThan(
              1e-12 * Math.max(1, scale) * n,
            );
          }
          for (let m = 0; m < n; m += 1) {
            const w = eigen.vectors[m] ?? [];
            const inner = v.reduce((sum, x, i) => sum + x * (w[i] ?? 0), 0);
            expect(inner).toBeCloseTo(m === k ? 1 : 0, 10);
          }
        });
        const trace = a.reduce((sum, row, i) => sum + (row[i] ?? 0), 0);
        const total = eigen.values.reduce((sum, v) => sum + v, 0);
        expect(Math.abs(trace - total)).toBeLessThan(1e-12 * Math.max(1, scale) * n);
        for (let k = 1; k < n; k += 1) {
          expect(eigen.values[k]).toBeLessThanOrEqual(eigen.values[k - 1] ?? Infinity);
        }
      }),
      { numRuns: 150 },
    );
  });

  it('sonlu olmayan girdi reddediliyor', () => {
    expect(
      jacobi([
        [1, Number.NaN],
        [Number.NaN, 1],
      ]),
    ).toBeNull();
  });
});

describe('§5 besinci — kosul sayisi', () => {
  it('bilinen matrisler', () => {
    expect(
      conditionNumber([
        [1, 0, 0],
        [0, 4, 0],
        [0, 0, 9],
      ]),
    ).toBeCloseTo(9, 12);
    expect(
      conditionNumber([
        [1, 0],
        [0, 1],
      ]),
    ).toBeCloseTo(1, 12);
    // [[2, 1], [1, 2]]: ozdegerler 3 ve 1.
    expect(
      conditionNumber([
        [2, 1],
        [1, 2],
      ]),
    ).toBeCloseTo(3, 12);
    expect(
      conditionNumber([
        [1, 1],
        [1, 1],
      ]),
    ).toBe(Number.POSITIVE_INFINITY);
  });
});

describe('evren, optimizer, taramalar', () => {
  it('evrenin ortalama korelasyonu tam olarak istenen deger, Σ pozitif tanimli', () => {
    for (const assets of [10, 11, 17, 30]) {
      for (const correlation of [0, 0.15, 0.4]) {
        const u = buildUniverse({ assets, correlation });
        let total = 0;
        for (let i = 0; i < assets; i += 1) {
          for (let j = i + 1; j < assets; j += 1) {
            total +=
              (u.covariance[i]?.[j] ?? 0) / ((u.volatilities[i] ?? 1) * (u.volatilities[j] ?? 1));
          }
        }
        expect(total / ((assets * (assets - 1)) / 2)).toBeCloseTo(correlation, 12);
        expect(cholesky(u.covariance)).not.toBeNull();
      }
    }
    expect(() => buildUniverse({ assets: 6, correlation: 0.4 })).toThrow();
  });

  it('agirliklar butceye uyuyor; en kucuk varyansli portfoy gradyan kosulunu sagliyor', () => {
    const u = buildUniverse({ assets: 12, correlation: 0.2 });
    const mv = meanVariance(u.covariance, u.means, 3) ?? [];
    const gmv = minimumVariance(u.covariance) ?? [];
    expect(mv.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
    expect(gmv.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
    // Σw her bilesende ayni (Lagrange kosulu).
    const sw = u.covariance.map((row) => row.reduce((s, v, j) => s + v * (gmv[j] ?? 0), 0));
    for (const v of sw) expect(v).toBeCloseTo(sw[0] ?? 0, 12);
    // Ortalama-varyans: μ − λΣw her bilesende ayni (butce kisitinin carpani).
    const gap = u.means.map(
      (m, i) => m - 3 * (u.covariance[i] ?? []).reduce((s, v, j) => s + v * (mv[j] ?? 0), 0),
    );
    for (const v of gap) expect(v).toBeCloseTo(gap[0] ?? 0, 12);
  });

  it('kosul taramasi: tekil isaretler N ≥ T ile ayni, shrinkage hep sonlu', () => {
    const result = last(
      runConditionSweep({
        assets: 12,
        correlation: 0.25,
        ratios: [0.5, 0.9, 1, 1.5],
        draws: 2,
        seed: 1,
      }),
    );
    expect(result.points.map((p) => p.singular)).toEqual([false, false, true, true]);
    expect(result.points.map((p) => Number.isFinite(p.sample ?? NaN))).toEqual([
      true,
      true,
      false,
      false,
    ]);
    expect(result.points.every((p) => Number.isFinite(p.shrunk ?? NaN))).toBe(true);
    expect(result.points[2]?.sampleWeight).toBeNull();
    expect(result.completed).toBe(result.total);
  });

  it('savrulma: shrinkage azaltiyor, sifirlamiyor (PRD §3.4)', () => {
    const result = last(
      runWeightScatter({
        assets: 20,
        correlation: 0.25,
        periods: 60,
        draws: 30,
        riskAversion: 3,
        seed: 2004,
      }),
    );
    const sample = dispersion(result.sample);
    const shrunk = dispersion(result.shrunk);
    expect(shrunk).toBeLessThan(sample);
    expect(shrunk).toBeGreaterThan(0.1);
  });
});
