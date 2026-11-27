import { defineConfig } from 'vitest/config';

// The verification tests are Monte Carlo runs with thousands of samples; the
// 5 s default is too tight on a loaded CI machine. Same rule as the site.
export default defineConfig({ test: { testTimeout: 30_000 } });
