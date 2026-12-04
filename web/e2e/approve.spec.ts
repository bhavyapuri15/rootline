import { expect, test } from '@playwright/test'
import { reviewerPassword, runExampleDiagnosis, signIn } from './helpers.ts'

test('a reviewer signs in, runs a diagnosis and approves it', async ({ page }) => {
  await signIn(page, 'reviewer', reviewerPassword())
  await expect(page.getByRole('note', { name: 'Prototype notice' })).toContainText('Prototype — decision support only')
  await expect(page.getByLabel('role: reviewer')).toBeVisible()

  const report = await runExampleDiagnosis(page)
  await expect(report.getByText('SUGGESTED', { exact: true })).toBeVisible()
  await expect(report.getByRole('button', { name: /Open cited evidence/ }).first()).toBeVisible()

  await report.getByLabel('Resolution (required to approve or edit)').fill('Replaced the disc spring stack (end-to-end test, synthetic data)')
  await report.getByRole('button', { name: 'Approve' }).click()
  await expect(report.getByRole('status')).toContainText('Saved: the report is now CONFIRMED.')
  await expect(report.getByRole('status')).toContainText(/Trusted incident INC-[A-Z0-9]+ was added to the knowledge base/)
  await expect(report.getByText('CONFIRMED', { exact: true }).first()).toBeVisible()
})
