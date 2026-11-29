// Browser end-to-end flow against a running app (backend + vite). See npm run e2e.
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import puppeteer from 'puppeteer-core'

const here = path.dirname(fileURLToPath(import.meta.url))
const BASE = (process.env.E2E_URL || 'http://localhost:5173').replace(/\/$/, '')
const CSV = path.resolve(here, process.env.E2E_CSV || '../../data/aerospace_requirements.csv')
const OUT = process.env.E2E_OUT || path.join(os.tmpdir(), 'reqcluster-e2e')
fs.mkdirSync(OUT, { recursive: true })
const DL = fs.mkdtempSync(path.join(os.tmpdir(), 'reqcluster-dl-'))

function findChrome() {
  if (process.env.CHROME) return process.env.CHROME
  const home = os.homedir()
  const globs = [
    // `npm run e2e:install` puts it here (inside the repo, so ~/.cache cleaners cannot remove it)
    [path.join(path.dirname(new URL(import.meta.url).pathname.replace(/^\/(\w:)/, '$1')), '.browsers', 'chrome-headless-shell'), /./, 'chrome-headless-shell'],
    [path.join(home, '.cache', 'ms-playwright'), /^chromium_headless_shell-/, 'chrome-headless-shell'],
    [path.join(home, '.cache', 'puppeteer', 'chrome-headless-shell'), /./, 'chrome-headless-shell'],
  ]
  for (const [root, re, bin] of globs) {
    if (!fs.existsSync(root)) continue
    const hits = []
    for (const d of fs.readdirSync(root).filter((n) => re.test(n)).sort().reverse()) {
      const sub = path.join(root, d)
      for (const e of [sub, ...fs.readdirSync(sub).map((n) => path.join(sub, n)), ...fs.readdirSync(sub).flatMap((n) => {
        const p = path.join(sub, n)
        return fs.statSync(p).isDirectory() ? fs.readdirSync(p).map((m) => path.join(p, m)) : []
      })]) {
        for (const ext of ['', '.exe']) {
          const f = path.join(e, bin + ext)
          if (fs.existsSync(f) && fs.statSync(f).isFile()) hits.push(f)
        }
      }
      if (hits.length) return hits[0]
    }
  }
  const common = ['/usr/bin/google-chrome', '/usr/bin/chromium', '/usr/bin/chromium-browser',
    'C:/Program Files/Google/Chrome/Application/chrome.exe',
    'C:/Program Files (x86)/Google/Chrome/Application/chrome.exe']
  const found = common.find((p) => fs.existsSync(p))
  if (!found) throw new Error('No Chrome found: run `npm run e2e:install` or set CHROME=/path/to/chrome')
  return found
}

const problems = []
const results = []
let page

const sleep = (ms) => new Promise((r) => setTimeout(r, ms))
const bodyText = () => page.evaluate(() => document.body.innerText)
const waitText = (text, timeout = 30000) =>
  page.waitForFunction((t) => document.body.innerText.includes(t), { timeout }, text)

// Click the smallest visible element of `tag` whose text contains `text`.
async function click(text, tag = 'button', timeout = 30000) {
  const h = await page.waitForFunction((t, g) => {
    const els = [...document.querySelectorAll(g)].filter((e) => e.textContent.includes(t) && !e.disabled && e.offsetParent)
    return els[0] || false
  }, { timeout }, text, tag)
  await h.asElement().click()
}

async function step(name, fn) {
  const t = Date.now()
  try {
    await fn()
    results.push([name, 'PASS', Date.now() - t])
    console.log(`PASS ${name} (${Date.now() - t})`)
  } catch (e) {
    results.push([name, 'FAIL', Date.now() - t])
    console.log(`FAIL ${name}: ${e.message.split('\n')[0]}`)
    await page.screenshot({ path: path.join(OUT, `fail-${name.replace(/\W+/g, '_')}.png`) }).catch(() => {})
  }
}

async function visit(sid, sub, heading) {
  await page.goto(`${BASE}/s/${sid}/${sub}`, { waitUntil: 'domcontentloaded' })
  await waitText(heading, 60000)
  await sleep(500)
  const t = await bodyText()
  if (/Failed to load|Something went wrong|Unexpected Application Error/i.test(t)) throw new Error('error banner on page')
  await page.screenshot({ path: path.join(OUT, `${sub.replace(/\W+/g, '_')}.png`) })
}

async function waitDownload(before, timeout = 60000) {
  const end = Date.now() + timeout
  while (Date.now() < end) {
    const fresh = fs.readdirSync(DL).filter((f) => !before.has(f) && !f.endsWith('.crdownload'))
    for (const f of fresh) {
      if (fs.statSync(path.join(DL, f)).size > 0) return f
    }
    await sleep(300)
  }
  throw new Error('no non-empty download')
}

const browser = await puppeteer.launch({ executablePath: findChrome(), headless: true, args: ['--no-sandbox'] })
page = await browser.newPage()
await page.setViewport({ width: 1440, height: 900 })
page.on('pageerror', (e) => problems.push(`pageerror: ${e.message}`))
page.on('console', (m) => { if (m.type() === 'error') problems.push(`console: ${m.text()}`) })
page.on('response', (r) => { if (r.status() >= 500) problems.push(`HTTP ${r.status()} ${r.url()}`) })
const cdp = await browser.target().createCDPSession()
await cdp.send('Browser.setDownloadBehavior', { behavior: 'allow', downloadPath: DL })

let sid
let firstCluster
const api = (p) => page.evaluate((u) => fetch(u).then((r) => r.json()), `${BASE}/api${p}`)

await step('upload', async () => {
  await page.goto(`${BASE}/`, { waitUntil: 'domcontentloaded' })
  const input = await page.waitForSelector('input[type=file]')
  await input.uploadFile(CSV)
  await click('Upload File')
  await waitText('Requirements', 60000)
})

await step('cluster', async () => {
  await click('Clustering Parameters')
  await click('Run Clustering Pipeline')
  await click('View Results', 'button', 180000)
  await page.waitForFunction(() => /\/s\/[^/]+\/overview/.test(location.pathname), { timeout: 30000 })
  sid = location_id(page.url())
  await waitText('Cluster Overview')
  const cl = await api(`/sessions/${sid}/clusters`)
  const list = Array.isArray(cl) ? cl : cl.clusters || []
  if (!list.length) throw new Error('0 clusters')
  firstCluster = list.find((c) => c.cluster_id >= 0)?.cluster_id ?? list[0].cluster_id
  await page.screenshot({ path: path.join(OUT, 'overview.png') })
})
function location_id(u) { return u.match(/\/s\/([^/]+)\//)[1] }

const pages = [
  ['scatter', 'UMAP Scatter Plot'], ['graph', 'Similarity Graph'], ['requirements', 'Requirements'],
  ['clusters/FIRST', null], ['enrichment', 'Phase 2 Enrichment'], ['refinement', 'Cluster Refinement'],
  ['review', 'Review Queue'], ['dependencies', 'Dependency Tree'], ['active-learning', 'Active Learning'],
  ['export', 'MBSE Export'],
]
for (const [sub, heading] of pages) {
  await step(`page:${sub.replace('/FIRST', '')}`, async () => {
    if (!sid) throw new Error('no session')
    await visit(sid, sub.replace('FIRST', firstCluster), heading ?? 'Requirements')
  })
}

await step('dependencies:build', async () => {
  await page.goto(`${BASE}/s/${sid}/dependencies`, { waitUntil: 'domcontentloaded' })
  await click('Build dependency tree', 'button', 60000)
  await page.waitForFunction(() => !document.body.innerText.includes('No dependency tree yet') &&
    document.body.innerText.includes('Graph Controls'), { timeout: 300000 })
  await page.screenshot({ path: path.join(OUT, 'dependencies-built.png') })
})

await step('refinement:suggest+accept', async () => {
  await page.goto(`${BASE}/s/${sid}/refinement`, { waitUntil: 'domcontentloaded' })
  await click('Analyze Clusters', 'button', 60000)
  await page.waitForFunction(() => !document.body.innerText.includes('Analyzing') ||
    [...document.querySelectorAll('button')].some((b) => b.textContent.trim() === 'Accept'), { timeout: 300000 })
  await sleep(1500)
  const has = await page.evaluate(() => [...document.querySelectorAll('button')].some((b) => b.textContent.trim() === 'Accept'))
  if (has) {
    await click('Accept')
    await sleep(1000)
  } else console.log('  note: no suggestions generated, accept skipped')
})

await step('move+review', async () => {
  await page.goto(`${BASE}/s/${sid}/requirements`, { waitUntil: 'domcontentloaded' })
  await click('Reassign', 'button', 60000)
  await page.waitForSelector('select')
  const target = await page.$$eval('.fixed select option', (o) => o.map((x) => x.value).find((v) => v !== '-1'))
  await page.select('.fixed select', target)
  await page.type('.fixed input[type=text]', 'e2e', { delay: 0 }).catch(() => {})
  await click('Reassign Cluster')
  await page.waitForFunction(() => !document.querySelector('.fixed select'), { timeout: 30000 })
  await page.goto(`${BASE}/s/${sid}/review`, { waitUntil: 'domcontentloaded' })
  await click('Approve', 'button', 30000)
  await waitText('Approved', 15000)
})

await step('export', async () => {
  await page.goto(`${BASE}/s/${sid}/export`, { waitUntil: 'domcontentloaded' })
  await waitText('MBSE Export')
  const names = await page.$$eval('h2', (h) => h.map((x) => x.textContent.trim()))
  if (names.length < 5) throw new Error(`only ${names.length} export formats`)
  const failed = []
  for (const n of names) {
    const before = new Set(fs.readdirSync(DL))
    try {
      await click(`Download ${n}`)
      const f = await waitDownload(before, 120000)
      console.log(`  ${n} -> ${f}`)
    } catch (e) { failed.push(`${n}: ${e.message}`) }
  }
  if (failed.length) throw new Error(failed.join('; '))
})

if (process.env.E2E_LLM === '1') {
  await step('enrichment', async () => {
    await page.goto(`${BASE}/s/${sid}/enrichment`, { waitUntil: 'domcontentloaded' })
    await click('Start Enrichment', 'button', 60000)
    await page.waitForFunction(() => document.querySelectorAll('table tbody tr').length > 0, { timeout: 600000 })
  })
}

console.log('SKIP delete: UI has no session deletion')

await step('console-clean', async () => {
  const bad = problems.filter((p) => !/ 409 /.test(p) && !/status of 409/.test(p))
  if (bad.length) throw new Error(`${bad.length} problems: ${[...new Set(bad)].slice(0, 5).join(' | ')}`)
})

await browser.close()
console.log('\nstep'.padEnd(34) + 'status  ms')
for (const [n, s, ms] of results) console.log(n.padEnd(33) + s.padEnd(8) + ms)
process.exit(results.some((r) => r[1] === 'FAIL') ? 1 : 0)
