import { readFileSync } from 'node:fs'
import { defineConfig } from 'vite'

const notices = [
  '../NOTICE',
  '../LICENSE',
  '../THIRD_PARTY_NOTICES.md',
  '../crates/mind-engine/src/rng/NOTICES.md',
  './src/vendor/ha-mr/LICENSE',
  './src/fonts/source-sans.OFL.txt',
  './src/fonts/source-code-pro.OFL.txt',
].map((path) => readFileSync(new URL(path, import.meta.url), 'utf8').trim()).join('\n\n')
const noticesFile = 'third-party-notices.txt'

export default defineConfig({
  base: './',
  build: { assetsInlineLimit: 0 },
  worker: { format: 'es' },
  plugins: [{
    name: 'third-party-notices',
    configureServer(server) {
      server.middlewares.use(`/${noticesFile}`, (_request, response) => {
        response.setHeader('content-type', 'text/plain; charset=utf-8')
        response.end(notices)
      })
    },
    generateBundle() {
      this.emitFile({ type: 'asset', fileName: noticesFile, source: notices })
    },
  }],
})
