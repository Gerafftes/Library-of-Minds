import { label } from './research-layout'
import type { Archive, FrozenAssessment, FrozenMetrics, Generation, Profile, WeightStats, WeightSummary } from './research-types'

export const pct = (n: number) => (100 * n).toFixed(1) + '%'
const fmt = (n: number) => n.toFixed(3)
export function node<K extends keyof HTMLElementTagNameMap>(tag: K, text = '') {
  const el = document.createElement(tag)
  el.textContent = text
  return el
}
export function table(heads: string[], rows: (string | number)[][]) {
  const wrap = node('div')
  wrap.className = 'lab-scroll'
  const t = node('table')
  const h = t.createTHead().insertRow()
  heads.forEach((title) => h.append(node('th', title)))
  const body = t.createTBody()
  rows.forEach((row) => {
    const tr = body.insertRow()
    row.forEach((value) => {
      tr.insertCell().textContent = String(value)
    })
  })
  wrap.append(t)
  return wrap
}
type Series = { name: string; points: [number, number][] }
function chart(title: string, xLabel: string, series: Series[]) {
  const figure = node('figure')
  const canvas = node('canvas')
  canvas.width = 900
  canvas.height = 190
  canvas.setAttribute('role', 'img')
  canvas.setAttribute('aria-label', title)
  figure.append(canvas, node('figcaption', title + ' · ' + series.map((s) => s.name).join(' / ')))
  const ctx = canvas.getContext('2d')
  const points = series.flatMap((s) => s.points)
  if (!ctx || !points.length) return figure
  let xmin = Infinity,
    ymin = Infinity,
    xmax = -Infinity,
    ymax = -Infinity
  for (const [x, y] of points) {
    xmin = Math.min(xmin, x)
    xmax = Math.max(xmax, x)
    ymin = Math.min(ymin, y)
    ymax = Math.max(ymax, y)
  }
  ctx.font = '13px monospace'
  ctx.fillStyle = '#b7c7c0'
  ctx.fillText(ymax.toFixed(2), 3, 18)
  ctx.fillText(ymin.toFixed(2), 3, 155)
  ctx.fillText(String(xmin), 64, 183)
  ctx.textAlign = 'center'
  ctx.fillText(xLabel, 450, 183)
  ctx.textAlign = 'right'
  ctx.fillText(String(xmax), 892, 183)
  ctx.strokeStyle = '#514a54'
  ctx.strokeRect(63, 10, 824, 149)
  const colors = ['#80d7aa', '#d796d3', '#e3b576', '#85b3e3']
  series.forEach((s, i) => {
    ctx.strokeStyle = ctx.fillStyle = colors[i % colors.length]
    ctx.lineWidth = 2
    ctx.setLineDash(i % 2 ? [6, 3] : [])
    ctx.beginPath()
    for (const [j, [x, y]] of s.points.entries()) {
      const px = 64 + ((x - xmin) / (xmax - xmin || 1)) * 822
      const py = 158 - ((y - ymin) / (ymax - ymin || 1)) * 147
      if (j === 0) ctx.moveTo(px, py)
      else ctx.lineTo(px, py)
      if (s.points.length === 1) ctx.fillRect(px - 2, py - 2, 4, 4)
    }
    ctx.stroke()
  })
  return figure
}
export function showProfiles(target: HTMLElement, profiles: Profile[]) {
  target.replaceChildren(
    table(
      [
        'Family / set',
        'Tasks',
        'Greedy exact',
        'Matching bytes',
        'Repeated bytes',
        'Target log P / byte',
        'Entropy (nats)',
        'Best constant',
        'Random',
        'Shuffled',
        'Exact gain vs constant (pp)',
        'Inference calls',
      ],
      profiles.map((p) => [
        label(p.family ?? 'mixed') + ' / ' + label(p.split),
        p.task_count,
        pct(p.exact_rate),
        pct(p.byte_match_rate),
        pct(p.repetition_rate),
        fmt(p.mean_log_probability),
        fmt(p.mean_output_entropy),
        pct(p.constant_exact_rate),
        pct(p.random_exact_rate),
        pct(p.shuffled_exact_rate),
        (100 * (p.exact_rate - p.constant_exact_rate)).toFixed(1),
        p.inference_calls,
      ])
    )
  )
  const details = node('details')
  details.append(node('summary', 'Prompts, targets and raw greedy bytes'))
  details.addEventListener('toggle', () => {
    if (details.open && details.childElementCount === 1)
      details.append(
        table(
          ['Set', 'Prompt', 'Target', 'Generated hex'],
          profiles.flatMap((p) =>
            p.examples.map((e) => [
              p.split,
              e.prompt,
              e.target,
              e.generated.map((b) => b.toString(16).padStart(2, '0')).join(' '),
            ])
          )
        )
      )
  })
  target.append(details)
}
export function showWeights(
  target: HTMLElement,
  current: WeightStats,
  before: WeightStats | undefined,
  selection: string
) {
  const select = (stats: WeightStats): WeightSummary =>
    stats.tensors.find((t) => t.name === selection)?.stats ??
    stats.layers.find((l) => l.layer === selection)?.stats ??
    stats.model
  const samples = [
    ...(before ? [{ name: 'Comparison', stats: before }] : []),
    { name: 'Selected', stats: current },
  ]
  const headings = [
    'Model',
    'Weights',
    'Mean',
    'SD',
    'Min',
    'Max',
    'Positive',
    'Negative',
    'Zeros',
    'Q8 limits',
    'L1',
    'L2 / Frobenius',
    'Matrix 1 / ∞',
  ]
  target.replaceChildren(
    chart(
      'Signed Q8 frequency',
      'Q8 code',
      samples.map((s) => ({ name: s.name, points: select(s.stats).histogram.map((n, i) => [i - 128, n]) }))
    ),
    table(
      headings,
      samples.map(({ name, stats }) => {
        const s = select(stats)
        const t = stats.tensors.find((t) => t.name === selection)
        return [
          name,
          s.count,
          fmt(s.mean),
          fmt(s.std_dev),
          fmt(s.min),
          fmt(s.max),
          pct(s.positive_fraction),
          pct(s.negative_fraction),
          pct(s.zero_fraction),
          pct(s.boundary_fraction),
          fmt(s.l1_norm),
          fmt(s.l2_norm),
          t?.matrix_one_norm != null && t.matrix_infinity_norm != null
            ? fmt(t.matrix_one_norm) + ' / ' + fmt(t.matrix_infinity_norm)
            : '—',
        ]
      })
    )
  )
}
export function trajectory(history: Generation[], guided = false) {
  return chart(guided ? 'Discovery fitness' : 'Discovery target log probability per byte', 'Completed generation', [
    { name: 'Best so far', points: history.map((g) => [g.generation, g.best]) },
    { name: 'Population mean', points: history.map((g) => [g.generation, g.mean]) },
  ])
}

export const optionalPct = (score: number | null) => score === null ? '—' : pct(score)

export function frozenDiagnostics(metrics: FrozenMetrics) {
  return table(
    ['Answer mass', 'Conditional accuracy', 'Conditional target probability', 'Pair exact', 'Correct reactions',
      'Output entropy (nats)', 'Dominant output'],
    [[pct(metrics.answer_mass), pct(metrics.conditional_accuracy), pct(metrics.conditional_target_probability),
      optionalPct(metrics.pair_exact), pct(metrics.correct_sensitivity), fmt(metrics.output_entropy), pct(metrics.dominant_output_rate)]]
  )
}

export function showFrozenAssessment(target: HTMLElement, assessment: FrozenAssessment, imported: boolean) {
  target.append(node('h4', imported ? 'Imported assessment' : assessment.exploratory ? 'Exploratory retest' : 'Frozen Core held-out results'))
  const banks = [assessment.validation, ...assessment.held_out]
  const name = (row: typeof banks[number]) => label(row.suite.split) + ' · ' + label(row.suite.condition)
  target.append(table(
    ['Test bank', 'Raw exact', 'Pair exact', 'Answer mass', 'Conditional accuracy', 'Conditional target probability',
      'Primary 95% interval', 'Constant', 'Random', 'Fixed position', 'First value'],
    banks.map((r) => {
      const score = (control: typeof r.controls.constant | null) => control ? pct(control.pair_exact ?? control.exact) : '—'
      return [name(r), pct(r.profile.exact_rate), optionalPct(r.metrics.pair_exact), pct(r.metrics.answer_mass),
        pct(r.metrics.conditional_accuracy), pct(r.metrics.conditional_target_probability),
        r.primary_interval.map(pct).join(' to '), score(r.controls.constant), score(r.controls.random),
        score(r.controls.position), score(r.controls.first_value)]
    })
  ))
  const probes = node('details')
  probes.append(node('summary', 'Input sensitivity'), table(
    ['Test bank', 'Changed input', 'Paired prompts', 'Changed output', 'Correct reaction', 'Mean total variation'],
    banks.flatMap((r) => [...r.sensitivity, ...(r.matched_base ? [r.matched_base] : [])].map((p) =>
      [name(r), label(p.kind), p.pairs, p.changed_output, pct(p.correct / p.pairs), fmt(p.mean_total_variation)]))
  ))
  target.append(probes)
}

export interface Trial {
  title: string
  method: string
  seed: number
  calls: number
  models: number
  tasks: number
  bytes: number
  ms: number
  memory: number
  best: number
  exact: number
  assessment: string
  held: number | null
  interpolation?: string
  extrapolation?: string
  fitness?: number
  history: Generation[]
}
export function comparisons(target: HTMLElement, trials: Trial[]) {
  const guided = trials.some((t) => t.fitness !== undefined)
  target.replaceChildren(
    table(
      [
        'Method',
        'Seed',
        'Models',
        'Calls',
        'Tasks',
        'Target bytes',
        'Active ms',
        'Accounted MiB',
        'Best log P',
        'Greedy exact',
        'Test status',
        ...(guided ? ['V2 fitness', 'Interpolation exact', 'Extrapolation exact'] : ['Held-out exact']),
      ],
      trials.map((t) => [
        label(t.method),
        t.seed,
        t.models,
        t.calls,
        t.tasks,
        t.bytes,
        t.ms,
        fmt(t.memory / 1048576),
        fmt(t.best),
        pct(t.exact),
        t.assessment,
        ...(guided ? [fmt(t.fitness ?? 0), t.interpolation ?? 'Untested', t.extrapolation ?? 'Untested'] :
          [t.held == null ? 'Untested' : pct(t.held)]),
      ])
    )
  )
  for (const seed of new Set(trials.map((t) => t.seed))) {
    target.append(
      chart(
        (guided ? 'Effort and discovery fitness · seed ' : 'Effort and discovery likelihood · seed ') + seed,
        'Cumulative inference calls',
        trials
          .filter((t) => t.seed === seed)
          .map((t) => ({
            name: label(t.method),
            points: [...t.history.map((g) => [g.calls, g.best] as [number, number]), [t.calls, t.fitness ?? t.best]],
          }))
      )
    )
  }
}

export function lineage(target: HTMLElement, archive: Archive, load: (index: number) => void) {
  const children = new Map<number, number[]>()
  archive.records.forEach((record, i) => {
    const p = record.origin.parent ?? -1
    const list = children.get(p)
    if (list) list.push(i)
    else children.set(p, [i])
  })
  const tree = node('details')
  tree.className = 'lab-tree'
  tree.append(node('summary', 'Model lineage · ' + archive.records.length + ' evaluated models'))
  function branch(parent: number) {
    const list = node('ul')
    const members = children.get(parent) ?? []
    let offset = 0
    function more() {
      const end = Math.min(members.length, offset + 32)
      for (; offset < end; offset++) {
        const i = members[offset],
          r = archive.records[i]
        const item = node('li'),
          d = node('details')
        d.append(
          node(
            'summary',
            `G${r.generation} · ${r.id.slice(0, 12)} · ${r.origin.kind} · ${r.origin.changes?.length ?? 0} edits`
          )
        )
        d.addEventListener('toggle', () => {
          if (!d.open || d.childElementCount > 1) return
          const b = node('button', 'Load this model')
          b.onclick = () => load(i)
          d.append(node('p', r.id), b)
          if (children.has(i)) d.append(branch(i))
        })
        item.append(d)
        list.append(item)
      }
      if (offset < members.length) {
        const b = node('button', 'Show more models')
        b.onclick = () => {
          b.remove()
          more()
        }
        list.append(b)
      }
    }
    more()
    return list
  }
  tree.addEventListener('toggle', () => {
    if (tree.open && tree.childElementCount === 1) tree.append(branch(-1))
  })
  target.replaceChildren(tree)
}
