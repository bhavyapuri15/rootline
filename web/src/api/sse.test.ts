import { describe, expect, it } from 'vitest'
import { ApiError } from './client'
import { diagnoseStream, readSse } from './sse'
import { mockApi, sse, json } from '@/test/utils'

function stream(...parts: string[]) {
  const enc = new TextEncoder()
  return new ReadableStream<Uint8Array>({
    start(c) {
      parts.forEach((p) => c.enqueue(enc.encode(p)))
      c.close()
    },
  })
}

describe('readSse', () => {
  it('reassembles messages split across chunks and drops comments', async () => {
    const out = []
    for await (const m of readSse(stream(': keep-alive\r\n\r\nevent: tr', 'ace\ndata: {"a":', '1}\n\nevent: result\ndata: line1\ndata: line2\n\n'))) out.push(m)
    expect(out).toEqual([
      { event: 'trace', data: '{"a":1}' },
      { event: 'result', data: 'line1\nline2' },
    ])
  })
})

describe('diagnoseStream', () => {
  it('reports each trace event and returns the result', async () => {
    mockApi({ 'POST /api/v1/diagnose/stream': () => sse([['trace', { seq: 1, name: 'parse_incident' }], ['result', { run_id: 'R1', outcome: 'REPORT' }]]) })
    const seen: string[] = []
    const out = await diagnoseStream({ description: 'x' }, { onTrace: (e) => seen.push(e.name) })
    expect(seen).toEqual(['parse_incident'])
    expect(out.run_id).toBe('R1')
  })

  it('turns an error event or an HTTP error into an ApiError', async () => {
    mockApi({ 'POST /api/v1/diagnose/stream': () => sse([['error', { status: 422, detail: 'bad input' }]]) })
    await expect(diagnoseStream({}, { onTrace: () => {} })).rejects.toEqual(new ApiError(422, 'bad input'))
    mockApi({ 'POST /api/v1/diagnose/stream': () => json({ detail: 'rate limit exceeded' }, 429) })
    await expect(diagnoseStream({}, { onTrace: () => {} })).rejects.toMatchObject({ status: 429, message: 'rate limit exceeded' })
  })

  it('fails when the stream ends without a result', async () => {
    mockApi({ 'POST /api/v1/diagnose/stream': () => sse([['trace', { seq: 1 }]]) })
    await expect(diagnoseStream({}, { onTrace: () => {} })).rejects.toMatchObject({ status: 502 })
  })
})
