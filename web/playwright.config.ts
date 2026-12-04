import { defineConfig, devices } from '@playwright/test'

/**
 * Runs against the real stack (`make up`: the web service on 127.0.0.1:8080 in front of the API, with
 * the local model). `e2e` is the reviewer approval test; `screenshots` writes docs/screenshots/.
 */
export default defineConfig({
  testDir: './e2e',
  timeout: 300_000,
  expect: { timeout: 15_000 },
  fullyParallel: false,
  workers: 1,
  reporter: [['list']],
  use: {
    baseURL: process.env.ROOTLINE_WEB_URL ?? 'http://127.0.0.1:8080',
    viewport: { width: 1440, height: 1000 },
    trace: 'retain-on-failure',
  },
  projects: [
    { name: 'e2e', testMatch: /approve\.spec\.ts/, use: { ...devices['Desktop Chrome'], viewport: { width: 1440, height: 1000 } } },
    { name: 'screenshots', testMatch: /screenshots\.spec\.ts/, use: { ...devices['Desktop Chrome'], viewport: { width: 1440, height: 1000 }, reducedMotion: 'reduce' } },
  ],
})
