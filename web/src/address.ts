const maxAddress = (1n << 64n) - 1n
const routePrefix = '#/mind/v1/'

export function parseAddress(input: string): string {
  const value = input.trim()
  if (!/^(?:[0-9]+|0x[0-9a-f]+)$/i.test(value)) {
    throw new Error('Enter a decimal or 0x hexadecimal address.')
  }
  const address = BigInt(value)
  if (address > maxAddress) {
    throw new Error('Mind addresses range from 0 to 18446744073709551615.')
  }
  return address.toString()
}

export function addressRoute(address: string) {
  return `${routePrefix}${address}`
}

export function parseRoute(hash: string) {
  if (hash.length > routePrefix.length + 20 || !/^#\/mind\/v1\/[0-9]+$/.test(hash)) {
    throw new Error('This link needs a V1 mind address between 0 and 18446744073709551615.')
  }
  return parseAddress(hash.slice(routePrefix.length))
}

export function adjacentAddress(address: string, offset: bigint) {
  return BigInt.asUintN(64, BigInt(address) + offset).toString()
}

export function randomAddress() {
  const [high, low] = crypto.getRandomValues(new Uint32Array(2))
  return ((BigInt(high) << 32n) | BigInt(low)).toString()
}
