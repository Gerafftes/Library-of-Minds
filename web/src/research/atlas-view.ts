import { atlasBenchmarks, atlasGroups, atlasMethods } from './atlas-types'
import type { AtlasCell, AtlasInspection, AtlasView } from './atlas-types'

export const atlasEl = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById('atlas-' + id) as T
export const count = (value: number) => value.toLocaleString('en')
const percent = (value: number) => (100 * value).toFixed(1) + '%'
const title = (tag: string) => tag.replaceAll('_', ' ').replace(/^./, c => c.toUpperCase())
const byte = (value: number) => {
  const hex = '0x' + value.toString(16).padStart(2, '0')
  return value >= 33 && value <= 126 ? String.fromCharCode(value) + ' · ' + hex : hex
}

function node<K extends keyof HTMLElementTagNameMap>(tag: K, text = '') {
  const element = document.createElement(tag)
  element.textContent = text
  return element
}

function table(headers: string[], rows: string[][]) {
  const wrapper = node('div')
  wrapper.className = 'lab-scroll'
  const result = node('table')
  const header = result.createTHead().insertRow()
  for (const text of headers) {
    const th = node('th', text)
    th.scope = 'col'
    header.append(th)
  }
  const body = result.createTBody()
  for (const values of rows) {
    const row = body.insertRow()
    for (const value of values) row.insertCell().textContent = value
  }
  wrapper.append(result)
  return wrapper
}

const bins = (i: number) => `[${(i / 10).toFixed(1)}, ${((i + 1) / 10).toFixed(1)}${i === 9 ? ']' : ')'}`
export const cellLabel = (index: number) =>
  `Output diversity ${bins(index % 10)} · correct input sensitivity ${bins(Math.floor(index / 10))}`

export function mountGrid(select: (cell: number) => void) {
  const grid = atlasEl('grid')
  const buttons = Array.from({ length: 100 }, (_, index) => {
    const button = node('button')
    button.type = 'button'
    button.className = 'atlas-cell'
    button.dataset.cell = String(index)
    button.onclick = () => select(index)
    button.onkeydown = event => {
      const row = Math.floor(index / 10), col = index % 10
      const origin = row * 10
      const target = {
        ArrowLeft: origin + Math.max(0, col - 1), ArrowRight: origin + Math.min(9, col + 1),
        ArrowUp: Math.min(9, row + 1) * 10 + col, ArrowDown: Math.max(0, row - 1) * 10 + col,
        Home: origin, End: origin + 9,
      }[event.key]
      if (target === undefined) return
      event.preventDefault()
      select(target)
      buttons[target].focus()
    }
    return button
  })
  for (let row = 9; row >= 0; row -= 1) grid.append(...buttons.slice(row * 10, row * 10 + 10))
  return buttons
}

function shade(cell: AtlasCell | undefined, color: string) {
  if (!cell) return 0
  if (color === 'quality') return cell.quality.primary === 0 ? 1 : Math.ceil(cell.quality.primary * 4) + 1
  return Math.min(5, 2 + Math.floor(Math.log10(cell.count)))
}

export function paintGrid(buttons: HTMLButtonElement[], view: AtlasView | undefined, selected: number | undefined, color: string) {
  buttons.forEach((button, index) => {
    const cell = view?.cells[index]
    const description = cell ? `${count(cell.count)} candidates, ${percent(cell.quality.primary)} best quality` : 'Empty cell'
    const label = cellLabel(index) + ' · ' + description
    button.setAttribute('aria-label', label)
    button.setAttribute('aria-pressed', String(index === selected))
    button.title = label
    button.tabIndex = index === (selected ?? 0) ? 0 : -1
    button.dataset.level = String(shade(cell, color))
    button.textContent = cell ? String(cell.count) : ''
  })
  atlasEl('legend').textContent = color === 'quality'
    ? 'Shade shows the best task accuracy. Cell numbers show candidates.'
    : 'Shade and cell numbers show evaluated candidates.'
  const stats = atlasEl('stats'), work = atlasEl('work')
  stats.hidden = work.hidden = !view
  if (!view) return
  const scope = view.config ? ' · ' + title(view.config.scope) : ''
  atlasEl('map-name').textContent = atlasGroups[view.group] + ' · ' + atlasBenchmarks[view.suite.benchmark] + scope
  const values = view.stats
  stats.textContent = `${values.occupied}/100 cells · QD ${values.qd_score.toFixed(3)} · ${count(values.unique_addresses)} unique addresses · ${values.improved_cells} cells improved`
  const calls = view.work
  work.textContent = `${count(calls.logical_calls)} logical logits · ${count(calls.transformer_calls)} Transformer calls · ${count(calls.readouts)} readouts · ${count(calls.prompt_bytes)} prompt bytes · ${(calls.duration_micros / 1e6).toFixed(2)} s · ${(calls.accounted_peak_bytes / 1048576).toFixed(2)} MiB accounted peak`
}

export function renderInspection(model: AtlasInspection) {
  const p = model.profile
  const id = node('p', model.id)
  id.className = 'lab-id'
  const origin = model.origin
  const provenance = {
    root: () => 'Seeded Q8 root',
    sample: () => origin.kind === 'sample' ? `${title(origin.distribution)} · seed ${origin.seed}` : '',
    mutation: () => origin.kind === 'mutation' ? `Q8 mutation · seed ${origin.seed} · parent ${origin.parent_id}` : '',
    imported: () => origin.kind === 'imported' ? `${origin.source} · ${origin.name}` : '',
  }[origin.kind]()
  const originText = node('p', provenance + ` · candidate ${model.ordinal}`)
  originText.className = 'atlas-provenance hint'
  const labels = p.labels.map(title)
  if (model.validated) labels.push('Independently validated')
  const names = node('p', labels.join(' · '))
  names.className = 'atlas-labels'
  names.hidden = labels.length === 0
  const metrics = node('dl')
  metrics.className = 'atlas-metrics'
  const values = [
    ['Output diversity', p.output_diversity.toFixed(3)], ['Correct reaction rate', percent(p.correct_reaction_rate)],
    ['Raw exact match', percent(p.raw_exact)], ['Pair exact match', p.pair_exact === null ? '—' : percent(p.pair_exact)],
    ['Answer mass', percent(p.answer_mass)], ['Conditional accuracy', percent(p.conditional_accuracy)],
    ['Conditional target probability', percent(p.conditional_target_probability)],
    ['Input sensitivity (mean TV)', percent(p.input_sensitivity)], ['Greedy entropy', p.greedy_entropy.toFixed(3) + ' nats'],
    ['Softmax entropy', p.output_entropy.toFixed(3) + ' nats'],
    ['Dominant byte', byte(p.dominant_byte) + ' · ' + percent(p.dominant_output_rate)],
    ['Weight sparsity', percent(p.weight_sparsity)], ['Mean target log probability', p.mean_target_log_probability.toFixed(3)],
  ]
  for (const [label, value] of values) metrics.append(node('dt', label), node('dd', value))
  const probes = node('details')
  probes.append(node('summary', 'Controlled reactions'), table(
    ['Change', 'Correct pairs', 'Changed outputs', 'Mean TV'],
    p.probes.map(row => [title(row.kind), `${row.correct}/${row.pairs}`, String(row.changed_output), percent(row.mean_total_variation)]),
  ))
  const outputs = node('details')
  outputs.append(node('summary', `Greedy outputs (${p.outputs.length})`))
  outputs.addEventListener('toggle', () => {
    if (!outputs.open || outputs.querySelector('table')) return
    outputs.append(table(['Prompt', 'Target', 'Greedy byte'], model.tasks.map(([prompt, target], index) =>
      [prompt, target, byte(p.outputs[index])])))
  })
  const content = atlasEl('model')
  content.replaceChildren(id, originText, names, metrics, probes, outputs)
  if (model.independent) {
    const independent = node('details')
    const result = model.independent
    const chance = (value: { exact: number; pair_exact: number | null } | null) =>
      value ? percent(value.pair_exact ?? value.exact) : '—'
    independent.append(node('summary', 'Independent results'), node('p', `Seed ${result.seed} · ${result.rounds} tags · ${result.comparisons} corrected comparisons`),
      table(['Bank', 'Raw exact', 'Pair exact', 'Primary 95% interval', 'Constant', 'Random', 'Position'],
        [result.validation, ...result.held_out].map((row, i) => [
          i === 0 ? 'Validation' : 'Held-out · ' + title(row.condition),
          percent(row.raw_exact), row.pair_exact === null ? '—' : percent(row.pair_exact),
          row.primary_interval.map(percent).join(' to '), chance(row.controls.constant),
          chance(row.controls.random), chance(row.controls.position),
        ]),
      ),
    )
    content.append(independent)
  }
}

export function renderComparison(rows: AtlasView[]) {
  const container = atlasEl('comparison')
  container.hidden = rows.length === 0
  container.replaceChildren(table(['Search', 'Logical logits', 'Coverage', 'QD score', 'Mean elite quality', 'Best quality', 'Improved cells'],
    rows.map(view => [
      atlasMethods[view.config!.method], count(view.work.logical_calls), percent(view.stats.coverage),
      view.stats.qd_score.toFixed(3), percent(view.stats.mean_elite_quality ?? 0),
      percent(view.stats.best_quality ?? 0), String(view.stats.improved_cells),
    ]),
  ))
}
