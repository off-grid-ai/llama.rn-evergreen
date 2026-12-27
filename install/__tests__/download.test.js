// The native-archive download against local servers that misbehave the way slow links and CDNs do.

const crypto = require('crypto')
const fs = require('fs')
const http = require('http')
const os = require('os')
const path = require('path')
const { downloadWithRetries } = require('../download')

const BODY = crypto.randomBytes(256 * 1024)
const HALF = BODY.length / 2
const sha = (buf) => crypto.createHash('sha256').update(buf).digest('hex')
const FAST = { idleMs: 300, retries: 3, backoffMs: 10 }

let server
let dir
let requests

// `handle(req, res, n)` serves the n-th request (0-based).
function serve(handle) {
  requests = []
  server = http.createServer((req, res) => {
    requests.push({ range: req.headers.range })
    handle(req, res, requests.length - 1)
  })
  return new Promise((resolve) => {
    server.listen(0, '127.0.0.1', () => resolve(`http://127.0.0.1:${server.address().port}/a.tar.gz`))
  })
}

// Honours "Range: bytes=N-" with a 206, as GitHub's and R2's CDNs do.
function sendFrom(req, res) {
  const match = /^bytes=(\d+)-$/.exec(req.headers.range || '')
  if (!match) {
    res.writeHead(200, { 'Content-Length': BODY.length })
    res.end(BODY)
    return
  }
  const start = Number(match[1])
  res.writeHead(206, {
    'Content-Length': BODY.length - start,
    'Content-Range': `bytes ${start}-${BODY.length - 1}/${BODY.length}`,
  })
  res.end(BODY.subarray(start))
}

beforeEach(() => {
  dir = fs.mkdtempSync(path.join(os.tmpdir(), 'llama-rn-dl-'))
})

afterEach(async () => {
  server.closeAllConnections?.()
  await new Promise((resolve) => server.close(resolve))
  fs.rmSync(dir, { recursive: true, force: true })
})

it('drops a download that stalls mid-file and resumes it from where it stopped', async () => {
  const url = await serve((req, res, n) => {
    if (n === 0) {
      res.writeHead(200, { 'Content-Length': BODY.length })
      res.write(BODY.subarray(0, HALF)) // then nothing, with the connection left open
      return
    }
    sendFrom(req, res)
  })
  const out = path.join(dir, 'a.partial')
  const lines = []
  await downloadWithRetries(url, out, { ...FAST, log: (l) => lines.push(l) })
  expect(sha(fs.readFileSync(out))).toBe(sha(BODY))
  expect(requests).toEqual([{ range: undefined }, { range: `bytes=${HALF}-` }])
  expect(lines[0]).toMatch(/no data for 0.3 s; trying again \(1 of 3\)/)
})

it('resumes a download whose connection is cut mid-file', async () => {
  const url = await serve((req, res, n) => {
    if (n === 0) {
      res.writeHead(200, { 'Content-Length': BODY.length })
      res.write(BODY.subarray(0, HALF), () => setTimeout(() => res.socket.destroy(), 20))
      return
    }
    sendFrom(req, res)
  })
  const out = path.join(dir, 'a.partial')
  await downloadWithRetries(url, out, FAST)
  expect(sha(fs.readFileSync(out))).toBe(sha(BODY))
  expect(requests[1].range).toBe(`bytes=${HALF}-`)
})

it('starts over cleanly when the server ignores Range and sends the whole file again', async () => {
  const url = await serve((req, res, n) => {
    res.writeHead(200, { 'Content-Length': BODY.length })
    if (n === 0) {
      res.write(BODY.subarray(0, HALF), () => setTimeout(() => res.socket.destroy(), 20))
      return
    }
    res.end(BODY) // Range asked for, whole file sent
  })
  const out = path.join(dir, 'a.partial')
  await downloadWithRetries(url, out, FAST)
  expect(requests[1].range).toBe(`bytes=${HALF}-`)
  expect(fs.statSync(out).size).toBe(BODY.length)
  expect(sha(fs.readFileSync(out))).toBe(sha(BODY))
})

it('never cuts a slow download that keeps sending bytes, however long it takes', async () => {
  const chunks = 12
  const size = BODY.length / chunks
  const url = await serve((req, res) => {
    res.writeHead(200, { 'Content-Length': BODY.length })
    let i = 0
    const timer = setInterval(() => {
      res.write(BODY.subarray(i * size, (i + 1) * size))
      i += 1
      if (i === chunks) {
        clearInterval(timer)
        res.end()
      }
    }, 150) // 12 × 150 ms = 1.8 s in all, six times the 300 ms idle limit
  })
  const out = path.join(dir, 'a.partial')
  await downloadWithRetries(url, out, FAST)
  expect(requests).toHaveLength(1)
  expect(sha(fs.readFileSync(out))).toBe(sha(BODY))
})

it('does not retry a missing file, so the next source is tried at once', async () => {
  const url = await serve((req, res) => {
    res.writeHead(404)
    res.end()
  })
  await expect(downloadWithRetries(url, path.join(dir, 'a.partial'), FAST)).rejects.toThrow(/status code 404/)
  expect(requests).toHaveLength(1)
})

it('gives up after its retries when every attempt stalls', async () => {
  const url = await serve((req, res) => {
    res.writeHead(200, { 'Content-Length': BODY.length })
    res.write(BODY.subarray(0, 1024))
  })
  await expect(downloadWithRetries(url, path.join(dir, 'a.partial'), FAST)).rejects.toThrow(/no data/)
  expect(requests).toHaveLength(4)
})

it('retries a server error and then succeeds', async () => {
  const url = await serve((req, res, n) => {
    if (n < 2) {
      res.writeHead(503)
      res.end()
      return
    }
    sendFrom(req, res)
  })
  const out = path.join(dir, 'a.partial')
  await downloadWithRetries(url, out, FAST)
  expect(requests).toHaveLength(3)
  expect(sha(fs.readFileSync(out))).toBe(sha(BODY))
})
