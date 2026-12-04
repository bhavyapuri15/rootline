/**
 * Screenshots of every page for docs/screenshots/, taken on the running stack after a diagnosis is run
 * through the UI (reduced motion, so the accents are still). Not part of `make test`.
 */
import { expect, test, type Page } from '@playwright/test'
import { reviewerPassword, runExampleDiagnosis, signIn } from './helpers.ts'

const OUT = '../docs/screenshots'

async function shot(page: Page, name: string) {
  await page.waitForLoadState('networkidle')
  await page.screenshot({ path: `${OUT}/${name}.png`, fullPage: true })
}

test('screenshots of every page', async ({ page }) => {
  await page.goto('/login')
  await expect(page.getByRole('heading', { name: 'Sign in' })).toBeVisible()
  await shot(page, 'login')

  await signIn(page, 'reviewer', reviewerPassword())
  const report = await runExampleDiagnosis(page)
  await shot(page, 'diagnose-report')
  await report.getByRole('button', { name: /Open cited evidence/ }).first().click()
  await expect(page.getByRole('dialog')).toBeVisible()
  await expect(page.getByRole('dialog').getByText('Cited text (untrusted data)')).toBeVisible()
  await shot(page, 'diagnose-citation')
  await page.keyboard.press('Escape')

  await report.getByRole('link', { name: /RUN-/ }).or(page.getByRole('link', { name: /RUN-/ })).first().click()
  await expect(page.getByRole('heading', { name: 'Execution timeline' })).toBeVisible()
  await page.getByRole('button', { name: /Show details of retrieve/ }).click()
  await shot(page, 'run-trace')

  await page.getByRole('link', { name: 'Knowledge Base' }).click()
  await expect(page.getByRole('table')).toBeVisible()
  await page.getByRole('button', { name: /Show incident INC-0007/ }).click()
  await shot(page, 'knowledge-base')

  await page.getByRole('link', { name: 'Evaluation' }).click()
  await page.getByLabel('Logged run').selectOption({ label: await diagnosisOption(page) })
  await expect(page.getByRole('heading', { name: 'Risk–coverage' })).toBeVisible()
  await shot(page, 'evaluation')
})

async function diagnosisOption(page: Page): Promise<string> {
  await page.getByLabel('Logged run').locator('option', { hasText: /^diagnosis ·/ }).first().waitFor({ state: 'attached' })
  const labels = await page.getByLabel('Logged run').locator('option').allTextContents()
  const label = labels.find((l) => l.startsWith('diagnosis ·'))
  if (!label) throw new Error('no logged diagnosis run to show')
  return label
}
