import { expect, type Page } from '@playwright/test'

export function reviewerPassword(): string {
  const password = process.env.ROOTLINE_SEED_REVIEWER_PASSWORD
  if (!password) throw new Error('set ROOTLINE_SEED_REVIEWER_PASSWORD (from .env) to run the end-to-end test')
  return password
}

export async function signIn(page: Page, username: string, password: string) {
  await page.goto('/login')
  await page.getByLabel('Username').fill(username)
  await page.getByLabel('Password', { exact: true }).fill(password)
  await page.getByRole('button', { name: 'Sign in' }).click()
  await expect(page.getByRole('heading', { name: 'Diagnose an incident' })).toBeVisible()
}

/** Fill in the synthetic example, run it and wait for the report (the local model takes ~30-60 s). */
export async function runExampleDiagnosis(page: Page) {
  await page.getByRole('button', { name: 'Fill in a synthetic example' }).click()
  await page.getByRole('button', { name: 'Run diagnosis' }).click()
  const progress = page.getByRole('region', { name: 'Agent progress' })
  await expect(progress.getByText('parse_incident')).toBeVisible({ timeout: 60_000 }) // streamed before the run ends
  const report = page.getByRole('region', { name: 'Report' })
  await expect(report.getByRole('heading', { name: 'Ranked suggested causes' })).toBeVisible({ timeout: 240_000 })
  return report
}
