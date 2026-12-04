/**
 * POST /diagnose/stream: server-sent events over fetch (EventSource cannot POST or send a bearer
 * token). Events: `trace` (one per node, tool call and check), then `result` or `error`.
 */
import { API_BASE, ApiError, authHeaders, checkUnauthorized, errorMessage } from './client'
import type { DiagnoseResult, StreamedTraceEvent } from './types'

export interface SseMessage {
  event: string
  data: string
}

/** Split a server-sent event stream into messages (comments and keep-alives are dropped). */
export async function* readSse(body: ReadableStream<Uint8Array>): AsyncGenerator<SseMessage> {
  const reader = body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  for (;;) {
    const { value, done } = await reader.read()
    buffer += decoder.decode(value, { stream: !done }).replace(/\r\n?/g, '\n')
    let cut: number
    while ((cut = buffer.indexOf('\n\n')) >= 0) {
      const block = buffer.slice(0, cut)
      buffer = buffer.slice(cut + 2)
      let event = 'message'
      const data: string[] = []
      for (const line of block.split('\n')) {
        if (line.startsWith(':')) continue
        const sep = line.indexOf(':')
        const field = sep < 0 ? line : line.slice(0, sep)
        const val = sep < 0 ? '' : line.slice(sep + 1).replace(/^ /, '')
        if (field === 'event') event = val
        else if (field === 'data') data.push(val)
      }
      if (data.length) yield { event, data: data.join('\n') }
    }
    if (done) return
  }
}

export interface StreamHandlers {
  onTrace: (event: StreamedTraceEvent) => void
  signal?: AbortSignal
}

/** Run a diagnosis (JSON body or multipart form with files), reporting each trace event as it arrives. */
export async function diagnoseStream(body: FormData | object, { onTrace, signal }: StreamHandlers): Promise<DiagnoseResult> {
  const isForm = body instanceof FormData
  let response: Response
  try {
    response = await globalThis.fetch(`${API_BASE}/diagnose/stream`, {
      method: 'POST',
      headers: { Accept: 'text/event-stream', ...authHeaders(), ...(isForm ? {} : { 'Content-Type': 'application/json' }) },
      body: isForm ? body : JSON.stringify(body),
      signal,
    })
  } catch (exc) {
    if (signal?.aborted) throw exc
    throw new ApiError(0, errorMessage(0, null))
  }
  if (!response.ok || !response.body) {
    checkUnauthorized(response.status)
    const detail = await response.json().catch(() => null)
    throw new ApiError(response.status, errorMessage(response.status, detail))
  }
  for await (const msg of readSse(response.body)) {
    if (msg.event === 'trace') onTrace(JSON.parse(msg.data) as StreamedTraceEvent)
    else if (msg.event === 'result') return JSON.parse(msg.data) as DiagnoseResult
    else if (msg.event === 'error') {
      const err = JSON.parse(msg.data) as { status?: number; detail?: unknown }
      throw new ApiError(err.status ?? 500, errorMessage(err.status ?? 500, err))
    }
  }
  throw new ApiError(502, 'The diagnosis stream ended without a result.')
}
