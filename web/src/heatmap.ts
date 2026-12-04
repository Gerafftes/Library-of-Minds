import type { MatrixInfo } from './protocol'

const negative = [80, 174, 211]
const neutral = [21, 33, 41]
const positive = [247, 177, 108]

export function drawHeatmap(canvas: HTMLCanvasElement, matrix: MatrixInfo, values: Float32Array) {
  canvas.width = matrix.columns
  canvas.height = matrix.rows
  const context = canvas.getContext('2d')
  if (!context) throw new Error('The browser could not draw the weight heatmap.')
  const image = context.createImageData(matrix.columns, matrix.rows)
  let limit = 0
  for (const weight of values) limit = Math.max(limit, Math.abs(weight))
  values.forEach((value, index) => {
    const color = value < 0 ? negative : positive
    const intensity = limit > 0 ? Math.abs(value) / limit : 0
    const offset = index * 4
    for (let channel = 0; channel < 3; channel += 1) {
      image.data[offset + channel] = neutral[channel] + intensity * (color[channel] - neutral[channel])
    }
    image.data[offset + 3] = 255
  })
  context.putImageData(image, 0, 0)
  return limit
}
