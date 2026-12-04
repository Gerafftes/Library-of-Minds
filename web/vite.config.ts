import { readFileSync } from 'node:fs'
import { defineConfig } from 'vite'

const notices = readFileSync(new URL('../engine/src/rng/NOTICES.md', import.meta.url), 'utf8')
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
