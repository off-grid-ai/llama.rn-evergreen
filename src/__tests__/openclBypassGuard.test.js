// The engine keeps two OpenCL safety guards on by default: hybrid models on an Adreno 830 load on the CPU,
// and state holds run only on GPUs whose restore is proven. `allow_opencl_hold` bypasses both, for device
// tests only (tests/stop_latency_test.cpp sets it from RN_ALLOW_OPENCL_HOLD). These checks fail if anything
// the app ships can switch it on.
const fs = require('fs')
const path = require('path')

const root = path.resolve(__dirname, '../..')
const shipped = ['cpp', 'android/src', 'ios', 'src']
const skipDirs = new Set(['node_modules', 'build', '__tests__', 'jniLibs', '.cxx'])
const exts = /\.(c|cc|cpp|h|hpp|m|mm|java|kt|ts|tsx|js)$/

function files(dir) {
  const full = path.join(root, dir)
  if (!fs.existsSync(full)) return []
  return fs.readdirSync(full, { withFileTypes: true }).flatMap((e) => {
    const rel = path.join(dir, e.name)
    if (e.isDirectory()) return skipDirs.has(e.name) ? [] : files(rel)
    return exts.test(e.name) ? [rel] : []
  })
}

const sources = shipped.flatMap(files).map((f) => [f, fs.readFileSync(path.join(root, f), 'utf8')])

describe('OpenCL guard bypass stays test-only', () => {
  it('finds the shipped sources', () => {
    expect(sources.some(([f]) => f === path.join('cpp', 'rn-llama.cpp'))).toBe(true)
  })

  it('no shipped source reads RN_ALLOW_OPENCL_HOLD', () => {
    expect(sources.filter(([, s]) => s.includes('RN_ALLOW_OPENCL_HOLD')).map(([f]) => f)).toEqual([])
  })

  it('no shipped source sets allow_opencl_hold', () => {
    const sets = /allow_opencl_hold\s*=(?!=)/
    const hits = sources
      .filter(([, s]) => sets.test(s))
      .map(([f, s]) => [f, s.split('\n').filter((l) => sets.test(l)).map((l) => l.trim())])
    // The only assignment allowed is the field's default in rn-llama.h.
    expect(hits).toEqual([[path.join('cpp', 'rn-llama.h'), ['bool allow_opencl_hold = false;']]])
  })

  it('the JS API has no way to pass it', () => {
    expect(sources.filter(([f, s]) => f.startsWith('src') && /allowopenclhold|allow_opencl_hold/i.test(s)).map(([f]) => f)).toEqual([])
  })
})
