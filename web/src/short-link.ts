// ha.mr v0, p2r3/ha.mr at e1241f25f3e193b070acc0485288961ec11ce34f.
// ASCII link alphabet from docs/alphabets.js in the same revision.
import { compress, decompress } from './vendor/ha-mr/compress.js'

const alphabet = "!#$&'()*+,-./0123456789:;=?~@ABCDEFGHIJKLMNOPQRSTUVWXYZ[]_abcdefghijklmnopqrstuvwxyz".split('')

export function shortLink(destination: string): string {
  try {
    const payload = compress(destination, alphabet)
    const link = 'https://ha.mr/#' + payload
    if (link.length < destination.length && new URL(decompress(payload, alphabet)).href === destination) return link
  } catch {
    // Share the original address if this URL cannot round-trip through the codec.
  }
  return destination
}
