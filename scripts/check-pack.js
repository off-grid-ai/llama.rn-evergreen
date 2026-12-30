#!/usr/bin/env node
// Fails when the npm package in a folder would ship broken: an entry point in package.json (main, module, types,
// react-native, and app.plugin.js) that is not in the pack, a lib/ build target missing, or a relative require() in a
// shipped install script that points at a file the pack leaves out. 0.13.0-b13705.12 shipped without
// install/download.js and .13 without lib/, and both passed every other check. It also fails when the bridge the package
// states is not the one of the code in it: phones would then refuse its engine packs.
//
//   node scripts/check-pack.js [package-folder]   (default: the current folder)

const fs = require('fs')
const path = require('path')
const { execFileSync } = require('child_process')
const { bridgeHash } = require('./engine-pack')

const dir = path.resolve(process.argv[2] || '.')
const pkg = JSON.parse(fs.readFileSync(path.join(dir, 'package.json'), 'utf8'))
const out = execFileSync('npm', ['pack', '--dry-run', '--json', '--ignore-scripts'], {
  cwd: dir,
  encoding: 'utf8',
  maxBuffer: 256 * 1024 * 1024,
})
const files = new Set(JSON.parse(out)[0].files.map((f) => f.path))
const problems = []

// An entry point resolves the way Node and Metro do: as written, or with a JS/TS extension or an index file.
const EXTENSIONS = ['.js', '.ts', '.tsx', '.d.ts', '.json']
const resolves = (entry) => {
  const base = path.posix.normalize(entry)
  const tries = [base, ...EXTENSIONS.flatMap((ext) => [base + ext, `${base}/index${ext}`])]
  return tries.some((t) => files.has(t))
}

;['main', 'module', 'types', 'react-native'].forEach((field) => {
  if (pkg[field] && !resolves(pkg[field])) problems.push(`package.json "${field}" points at ${pkg[field]}, not in the pack`)
})

const bob = pkg['react-native-builder-bob']
if (bob) {
  ;(bob.targets || []).forEach((target) => {
    const name = Array.isArray(target) ? target[0] : target
    const folder = `${bob.output}/${name}/`
    if (![...files].some((f) => f.startsWith(folder))) problems.push(`${folder} is missing: run bob build before packing`)
  })
}

// Relative requires in the install scripts, the bin tools and the Expo plugin must land inside the pack.
const REQUIRE = /require\(\s*["'](\.{1,2}\/[^"']+)["']\s*\)/g
;[...files]
  .filter((file) => /^(install|bin)\/.*\.js$/.test(file) || file === 'app.plugin.js')
  .forEach((file) => {
    const source = fs.readFileSync(path.join(dir, file), 'utf8')
    Array.from(source.matchAll(REQUIRE), (m) => m[1]).forEach((request) => {
      const target = path.posix.join(path.posix.dirname(file), request)
      if (!resolves(target)) problems.push(`${file} requires ${request}, which the pack leaves out`)
    })
  })

const bridge = bridgeHash(dir)
if (pkg.offgrid?.engineBridge !== bridge)
  problems.push(`package.json states bridge ${pkg.offgrid?.engineBridge}, its code is ${bridge}: run node scripts/engine-pack.js stamp`)

if (problems.length > 0) {
  console.error(`${pkg.name}@${pkg.version} would ship broken:\n- ${problems.join('\n- ')}`)
  process.exit(1)
}
console.log(`${pkg.name}@${pkg.version}: ${files.size} files, every entry point and install require is in the pack`)
