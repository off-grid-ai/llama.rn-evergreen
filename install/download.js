// Downloads one native archive so that a slow or flaky link still finishes:
// - a connection that sends no bytes for `idleMs` is dropped (there is no cap on total time, so a slow
//   but steady download is never cut);
// - a dropped or stalled download is retried up to `retries` times with backoff, resuming from the
//   bytes already on disk when the server honours Range, and starting over cleanly when it does not;
// - a missing file (404 and other 4xx) is not retried, so the next source is tried at once.
// The caller still checks the SHA-256 of the finished file; nothing here replaces that check.

const fs = require('fs')
const http = require('http')
const https = require('https')
const { pipeline } = require('stream/promises')

const MAX_REDIRECTS = 5

class PermanentError extends Error {}

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms))

function get(url, headers, idleMs, redirectCount = 0) {
  return new Promise((resolve, reject) => {
    const transport = new URL(url).protocol === 'http:' ? http : https
    const req = transport.get(url, { headers }, (response) => {
      const { statusCode = 0, headers: responseHeaders } = response
      if (statusCode >= 300 && statusCode < 400 && responseHeaders.location) {
        response.resume()
        if (redirectCount >= MAX_REDIRECTS) {
          reject(new PermanentError(`Too many redirects while downloading ${url}`))
          return
        }
        resolve(get(new URL(responseHeaders.location, url).toString(), headers, idleMs, redirectCount + 1))
        return
      }
      resolve({ req, response })
    })
    // Socket inactivity, not total time: it restarts with every chunk received.
    req.setTimeout(idleMs, () => {
      req.idleError = new Error(`no data for ${idleMs / 1000} s`)
      req.destroy(req.idleError)
    })
    req.on('error', reject)
  })
}

async function downloadOnce(url, partialPath, idleMs) {
  const have = fs.existsSync(partialPath) ? fs.statSync(partialPath).size : 0
  const headers = { 'User-Agent': 'llama.rn postinstall' }
  if (have > 0) headers.Range = `bytes=${have}-`
  const { req, response } = await get(url, headers, idleMs)
  const { statusCode = 0 } = response

  let append = false
  if (statusCode === 206 && have > 0) {
    const range = String(response.headers['content-range'] || '')
    if (!range.startsWith(`bytes ${have}-`)) {
      response.resume()
      fs.rmSync(partialPath, { force: true })
      throw new Error(`server resumed at the wrong place (${range || 'no Content-Range'}); starting over`)
    }
    append = true
  } else if (statusCode === 416 && have > 0) {
    // The partial file is as long as (or longer than) the archive: start over on the next try.
    response.resume()
    fs.rmSync(partialPath, { force: true })
    throw new Error('server refused the resume range; starting over')
  } else if (statusCode !== 200) {
    response.resume()
    const message = `Download failed for ${url} with status code ${statusCode}`
    // 408 and 429 are worth another try; any other 4xx will not change.
    if (statusCode >= 400 && statusCode < 500 && statusCode !== 408 && statusCode !== 429) {
      throw new PermanentError(message)
    }
    throw new Error(message)
  }

  try {
    await pipeline(response, fs.createWriteStream(partialPath, { flags: append ? 'a' : 'w' }))
  } catch (error) {
    throw req.idleError || new Error(`connection closed before the file ended (${error.message})`)
  }
  const expected = Number(response.headers['content-length'])
  const written = fs.statSync(partialPath).size - (append ? have : 0)
  if (Number.isFinite(expected) && written !== expected) {
    throw new Error(`connection closed after ${written} of ${expected} bytes`)
  }
}

/**
 * Download `url` into `partialPath`, resuming and retrying as described above.
 * `log` gets one line per failed attempt. Resolves when the whole body is on disk.
 */
async function downloadWithRetries(url, partialPath, options = {}) {
  const { idleMs = 60000, retries = 3, backoffMs = 2000, log = () => {} } = options
  let lastError
  // Attempts are sequential on purpose: each one resumes from what the one before left on disk.
  /* eslint-disable no-await-in-loop */
  for (let attempt = 0; attempt <= retries; attempt += 1) {
    if (attempt > 0) await sleep(backoffMs * 2 ** (attempt - 1))
    try {
      await downloadOnce(url, partialPath, idleMs)
      return
    } catch (error) {
      lastError = error
      if (error instanceof PermanentError) break
      if (attempt < retries) log(`llama.rn: ${url}: ${error.message}; trying again (${attempt + 1} of ${retries})`)
    }
  }
  /* eslint-enable no-await-in-loop */
  throw lastError
}

module.exports = { downloadWithRetries, PermanentError }
