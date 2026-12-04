export const babelLength = 108_288
export const babelAddressVersion = 'babel-q8-v1'
export const maxBabelResults = Math.floor(8 * 1024 * 1024 / babelLength)
const magic = new TextEncoder().encode('LOM-BABEL-Q8-V1\0')
const modelIdPattern = /^[0-9a-f]{64}$/
export const babelHexLength = babelLength * 2
export type BabelBytes = Uint8Array<ArrayBuffer>

export function isBabelId(value: unknown): value is string {
  return typeof value === 'string' && value.length === 64 && modelIdPattern.test(value)
}

export function babelRoute(id?: string) {
  return id === undefined ? '#/babel' : `#/babel/${id}`
}

export function parseBabelHex(value: string): BabelBytes {
  if (value.length !== babelHexLength || /[^0-9a-fA-F]/.test(value)) {
    throw new Error('Enter exactly 216,576 hexadecimal characters for the Q8 address.')
  }
  const bytes = new Uint8Array(babelLength)
  for (let index = 0; index < bytes.length; index += 1) {
    bytes[index] = Number.parseInt(value.slice(2 * index, 2 * index + 2), 16)
  }
  return bytes
}

export async function babelDigest(address: BabelBytes): Promise<BabelBytes> {
  if (address.length !== babelLength) throw new Error('Invalid Q8 address length.')
  const payload = new Uint8Array(magic.length + address.length)
  payload.set(magic)
  payload.set(address, magic.length)
  return new Uint8Array(await crypto.subtle.digest('SHA-256', payload))
}

export function hexBytes(bytes: Iterable<number>, separator = '') {
  return Array.from(bytes, (byte) => byte.toString(16).padStart(2, '0')).join(separator)
}

export async function readBabelAddressFile(file: File): Promise<BabelBytes> {
  if (file.size === magic.length + babelLength + 32) {
    const bytes = new Uint8Array(await file.arrayBuffer())
    if (!magic.every((byte, index) => byte === bytes[index])) throw new Error('Invalid .babel address header.')
    const address = bytes.slice(magic.length, magic.length + babelLength)
    const digest = await babelDigest(address)
    if (!digest.every((byte, index) => byte === bytes[magic.length + babelLength + index])) {
      throw new Error('The .babel address checksum does not match.')
    }
    return address
  }
  if (file.size > babelHexLength + 2) throw new Error('Choose a .babel file or a full raw hexadecimal address file.')
  return parseBabelHex((await file.text()).replace(/\r?\n$/, ''))
}

export function encodeBabelAddress(address: BabelBytes) {
  let value = ''
  for (let index = 0; index < address.length; index += 4096) {
    value += String.fromCharCode(...address.subarray(index, index + 4096))
  }
  return btoa(value)
}

export function decodeBabelAddress(value: string): BabelBytes {
  if (value.length !== babelLength * 4 / 3) throw new Error('Invalid Q8 address encoding.')
  const decoded = atob(value)
  if (decoded.length !== babelLength) throw new Error('Invalid Q8 address length.')
  return Uint8Array.from(decoded, (character) => character.charCodeAt(0))
}

export function sequentialBabelLimit(address: BabelBytes) {
  for (let index = 4; index < address.length; index += 1) {
    if (address[index] !== 255) return 0x1_0000_0000
  }
  return 0x1_0000_0000 - new DataView(address.buffer, address.byteOffset).getUint32(0, true)
}

export function downloadFile(name: string, blob: Blob) {
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = name
  document.body.append(link)
  link.click()
  link.remove()
  setTimeout(() => URL.revokeObjectURL(url), 10_000)
}
