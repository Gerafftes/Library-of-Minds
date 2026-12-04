import './heatmap.css'
import type { MatrixInfo } from './protocol'

const negative = [189, 119, 182]
const neutral = [36, 37, 41]
const positive = [128, 215, 170]

function tickStep(target: number) {
  const magnitude = 10 ** Math.floor(Math.log10(target))
  const fraction = target / magnitude
  const factor = [1, 2, 5, 10].find((candidate) => fraction <= candidate) ?? 10
  return magnitude * factor
}

function tick(text: string, fraction: number) {
  const label = document.createElement('span')
  label.textContent = text
  label.style.setProperty('--tick-position', `${100 * fraction}%`)
  return label
}

function indexTicks(size: number, intervals: number) {
  const last = size - 1
  const step = Math.max(1, tickStep(Math.max(1, last / intervals)))
  return Array.from({ length: Math.floor(last / step) + 1 }, (_, index) => {
    const cell = index * step
    return tick(String(cell), (cell + 0.5) / size)
  })
}

function weightTicks(limit: number) {
  const step = tickStep(limit / 5)
  const count = Math.floor(limit / step)
  const decimals = Math.max(0, -Math.floor(Math.log10(step)))
  return Array.from({ length: 2 * count + 1 }, (_, index) => {
    const value = (count - index) * step
    const magnitude = Number(Math.abs(value).toFixed(decimals))
    return tick(value < 0 ? `−${magnitude}` : String(magnitude), (1 - value / limit) / 2)
  })
}

export function clearHeatmap(canvas: HTMLCanvasElement) {
  canvas.getContext('2d')?.clearRect(0, 0, canvas.width, canvas.height)
  const chart = canvas.closest('.matrix-chart')
  chart?.querySelectorAll('.matrix-x-ticks, .matrix-y-ticks, .matrix-color-ticks')
    .forEach((labels) => labels.replaceChildren())
}

export function drawHeatmap(canvas: HTMLCanvasElement, matrix: MatrixInfo, values: Float32Array) {
  canvas.width = matrix.columns
  canvas.height = matrix.rows
  const context = canvas.getContext('2d')
  if (!context) throw new Error('The browser could not draw the weight heatmap.')
  const image = context.createImageData(matrix.columns, matrix.rows)
  let limit = 0
  for (const weight of values) limit = Math.max(limit, Math.abs(weight))
  const scale = limit || 1
  values.forEach((value, index) => {
    const color = value < 0 ? negative : positive
    const intensity = Math.abs(value) / scale
    const offset = index * 4
    for (let channel = 0; channel < 3; channel += 1) {
      image.data[offset + channel] = neutral[channel] + intensity * (color[channel] - neutral[channel])
    }
    image.data[offset + 3] = 255
  })
  context.putImageData(image, 0, 0)
  const chart = canvas.closest('.matrix-chart')
  chart?.querySelector('.matrix-y-ticks')?.replaceChildren(...indexTicks(matrix.rows, 6))
  chart?.querySelector('.matrix-x-ticks')?.replaceChildren(...indexTicks(matrix.columns, 7))
  chart?.querySelector('.matrix-color-ticks')?.replaceChildren(...weightTicks(scale))
}
