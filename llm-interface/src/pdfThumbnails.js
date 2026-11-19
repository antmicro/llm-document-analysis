import * as pdfjsLib from 'pdfjs-dist';
import pdfWorkerSource from 'pdfjs-dist/build/pdf.worker.min.mjs?raw';

function installGetOrInsertComputed(proto) {
    if (proto && typeof proto.getOrInsertComputed !== 'function') {
        Object.defineProperty(proto, 'getOrInsertComputed', {
            configurable: true,
            writable: true,
            value: function (key, computer) {
                if (this.has(key)) return this.get(key);
                const value = computer(key, this);
                this.set(key, value);
                return value;
            }
        });
    }
}

if (typeof Map !== 'undefined') installGetOrInsertComputed(Map.prototype);
if (typeof WeakMap !== 'undefined') installGetOrInsertComputed(WeakMap.prototype);

// pdfjs-dist v6 uses Map/WeakMap.prototype.getOrInsertComputed (a recent API) inside
// the worker during page.render(). Older browsers (e.g. Firefox ESR) lack it, so the
// worker script is prefixed with a polyfill and loaded as a module Blob worker to
// install the method in the worker's own realm.
const workerPolyfill = `
(function () {
    function install(proto) {
        if (proto && typeof proto.getOrInsertComputed !== 'function') {
            Object.defineProperty(proto, 'getOrInsertComputed', {
                configurable: true,
                writable: true,
                value: function (key, computer) {
                    if (this.has(key)) return this.get(key);
                    var value = computer(key, this);
                    this.set(key, value);
                    return value;
                }
            });
        }
    }
    install(Map.prototype);
    install(WeakMap.prototype);
})();
`;

const workerBlob = new Blob([workerPolyfill + pdfWorkerSource], { type: 'text/javascript' });
pdfjsLib.GlobalWorkerOptions.workerPort = new Worker(URL.createObjectURL(workerBlob), { type: 'module' });

const docCache = new Map();

function loadDocument(url) {
    if (!docCache.has(url)) {
        const task = pdfjsLib.getDocument({ url, disableFontFace: true, isEvalSupported: false });
        const promise = task.promise.catch((err) => {
            docCache.delete(url);
            throw err;
        });
        docCache.set(url, promise);
    }
    return docCache.get(url);
}

// Renders a single page to a data URL. The full page is scaled to fit the target
// box and centered on a white background. `bbox` is accepted for call-site
// compatibility but is intentionally ignored so every tile shows the whole page.
export async function getPageThumbnail(url, pageNumber, _bbox, targetWidth = 200, targetHeight = 260) {
    const doc = await loadDocument(url);
    if (!(Number.isFinite(pageNumber) && pageNumber >= 1 && pageNumber <= doc.numPages)) {
        console.warn('[pdfThumbnails] page out of range', { url: url, pageNumber, numPages: doc.numPages });
    }
    const page = await doc.getPage(pageNumber);
    const base = page.getViewport({ scale: 1 });

    const scale = Math.min(4, Math.max(0.1, Math.min(targetWidth / base.width, targetHeight / base.height)));
    const viewport = page.getViewport({ scale });

    const canvas = document.createElement('canvas');
    canvas.width = Math.max(1, Math.ceil(viewport.width));
    canvas.height = Math.max(1, Math.ceil(viewport.height));
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    await page.render({ canvasContext: ctx, viewport }).promise;

    const tile = document.createElement('canvas');
    tile.width = targetWidth;
    tile.height = targetHeight;
    const tileCtx = tile.getContext('2d');
    tileCtx.fillStyle = '#ffffff';
    tileCtx.fillRect(0, 0, tile.width, tile.height);

    const fit = Math.min(tile.width / canvas.width, tile.height / canvas.height);
    const w = canvas.width * fit;
    const h = canvas.height * fit;
    const ox = (tile.width - w) / 2;
    const oy = (tile.height - h) / 2;
    tileCtx.drawImage(canvas, 0, 0, canvas.width, canvas.height, ox, oy, w, h);

    page.cleanup();
    return tile.toDataURL('image/png');
}
