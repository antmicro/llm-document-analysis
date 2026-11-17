import { cpSync, existsSync, mkdirSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const root = resolve(here, '..');
const outDir = resolve(root, '../llm_document_analysis/website/frontend');
const fontsDir = resolve(outDir, 'fonts');

const bundle = resolve(root, 'dist/llm.iife.js');
if (!existsSync(bundle)) {
    throw new Error('dist/llm.iife.js not found - run `npm run build` (vite build) first.');
}

const styles = resolve(root, 'aesir/src/styles');

mkdirSync(outDir, { recursive: true });
mkdirSync(fontsDir, { recursive: true });
cpSync(bundle, resolve(outDir, 'llm.iife.js'));

for (const css of ['aesir-global.css', 'aesir-typography.css', 'aesir-motion.css']) {
    cpSync(resolve(styles, css), resolve(outDir, css));
}

for (const font of ['Inter.woff2', 'Mono.woff2']) {
    cpSync(resolve(styles, 'fonts', font), resolve(fontsDir, font));
}

console.log(`Deployed frontend assets to ${outDir}`);
