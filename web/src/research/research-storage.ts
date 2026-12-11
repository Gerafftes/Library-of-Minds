import type { AtlasGroup, AtlasMethod, AtlasSuite } from './atlas-types'

export interface SavedRun {
  id: string
  title: string
  bytes: number
  kind?: 'lineage' | 'atlas'
  atlas?: { group: AtlasGroup; benchmark: AtlasSuite['benchmark']; method?: AtlasMethod }
  imported: boolean
  text: string
}
let connection: Promise<IDBDatabase> | undefined
function open() {
  return (connection ??= new Promise<IDBDatabase>((resolve, reject) => {
    const request = indexedDB.open('library-of-minds-research', 3)
    request.onupgradeneeded = (event) => {
      if (event.oldVersion < 1) {
        request.result.createObjectStore('headers', { keyPath: 'id' })
        request.result.createObjectStore('archives')
      }
      if (event.oldVersion < 2) request.result.createObjectStore('exposures')
      if (event.oldVersion > 0) {
        const tx = request.transaction!
        const exposures = tx.objectStore('exposures')
        const scan = tx.objectStore('archives').openCursor()
        scan.onsuccess = () => {
          const cursor = scan.result
          if (!cursor) return
          try {
            const a = JSON.parse(cursor.value)
            if (
              a?.assessment &&
              typeof a.generator_version === 'string' &&
              typeof a.config?.family === 'string'
            ) {
              exposures.put(true, a.generator_version + '/' + a.config.family)
            }
          } catch {
            // An unreadable legacy entry must not prevent access to other saved runs.
          }
          cursor.continue()
        }
      }
    }
    request.onsuccess = () => {
      const db = request.result
      db.onversionchange = () => {
        db.close()
        connection = undefined
      }
      resolve(db)
    }
    request.onerror = () => {
      connection = undefined
      reject(request.error)
    }
  }))
}
function result<T>(r: IDBRequest<T>): Promise<T> {
  return new Promise((resolve, reject) => {
    r.onsuccess = () => resolve(r.result)
    r.onerror = () => reject(r.error)
  })
}
export async function listRuns(): Promise<Omit<SavedRun, 'text'>[]> {
  const db = await open()
  return result(db.transaction('headers').objectStore('headers').getAll())
}
export async function readRun(id: string): Promise<SavedRun | undefined> {
  const db = await open()
  const tx = db.transaction(['headers', 'archives'])
  const [header, text] = await Promise.all([
    result(tx.objectStore('headers').get(id)),
    result(tx.objectStore('archives').get(id)),
  ])
  return header && { ...header, text }
}
export async function storeRun(run: SavedRun, budget: number) {
  if (!Number.isFinite(budget) || budget <= 0) throw new Error('Invalid local archive budget.')
  const db = await open()
  const tx = db.transaction(['headers', 'archives'], 'readwrite')
  return new Promise<void>((resolve, reject) => {
    const headers = tx.objectStore('headers')
    let message = ''
    const request = headers.getAll()
    request.onsuccess = () => {
      const used = (request.result as SavedRun[]).reduce(
        (sum, item) => sum + (item.id === run.id ? 0 : item.bytes),
        0
      )
      if (used + run.bytes > budget) {
        message = 'Local storage budget reached. Export this run or increase the archive budget.'
        tx.abort()
        return
      }
      const { text, ...header } = run
      headers.put(header)
      tx.objectStore('archives').put(text, run.id)
    }
    tx.oncomplete = () => resolve()
    tx.onabort = () => reject(new Error(message || tx.error?.message || 'Archive could not be saved.'))
  })
}

// All seeds of a family draw from the same finite instance bank. Reserve the first local test
// before showing any held-out output, including across simultaneous browser tabs.
export async function markTestExposure(generatorVersion: string, family: string): Promise<boolean> {
  const db = await open()
  const tx = db.transaction('exposures', 'readwrite')
  const store = tx.objectStore('exposures'),
    key = generatorVersion + '/' + family
  return new Promise((resolve, reject) => {
    let repeated = false
    const read = store.get(key)
    read.onsuccess = () => {
      repeated = read.result === true
      store.put(true, key)
    }
    tx.oncomplete = () => resolve(repeated)
    tx.onabort = () => reject(tx.error)
  })
}
