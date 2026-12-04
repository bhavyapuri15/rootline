import { useState, type FormEvent } from 'react'
import { HelpCircle } from 'lucide-react'
import type { FollowUpField } from '@/api/types'
import { Button } from '@/components/ui/Button'
import { Card, CardHeader } from '@/components/ui/Card'
import { TextField } from '@/components/ui/Field'

const PLACEHOLDER: Record<FollowUpField, string> = {
  machine_id: 'e.g. HYD-PR-01',
  error_code: 'e.g. E-HYD-201',
  symptoms: 'readings, noises, when it happens',
}

interface Props {
  questions: string[]
  fields: FollowUpField[]
  running: boolean
  onSubmit: (answers: Partial<Record<FollowUpField, string>>) => void
}

/** The agent needs more information: one answer per question, then the diagnosis runs again. */
export function FollowUp({ questions, fields, running, onSubmit }: Props) {
  const [answers, setAnswers] = useState<Partial<Record<FollowUpField, string>>>({})
  function submit(e: FormEvent) {
    e.preventDefault()
    onSubmit(answers)
  }
  return (
    <Card aria-labelledby="follow-up-title" className="border-amber-200">
      <CardHeader id="follow-up-title" title="Follow-up questions" aside={<HelpCircle aria-hidden="true" className="size-4 text-amber-700" />} />
      <p className="mb-3 text-xs text-slate-600">A few details are missing. Answer what you can and continue.</p>
      <form className="space-y-3.5" onSubmit={submit}>
        {questions.map((q, i) => {
          const field = fields[i]
          if (!field) return null
          return (
            <TextField
              key={field}
              label={`${i + 1}. ${q}`}
              mono={field !== 'symptoms'}
              placeholder={PLACEHOLDER[field]}
              value={answers[field] ?? ''}
              onChange={(e) => setAnswers({ ...answers, [field]: e.target.value })}
            />
          )
        })}
        <Button type="submit" variant="outline" size="sm" className="w-full" disabled={running}>
          Submit answers and continue
        </Button>
      </form>
    </Card>
  )
}
