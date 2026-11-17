import { defineConfig } from 'vite';
import { svelte } from '@sveltejs/vite-plugin-svelte';
import path from 'path';

export default defineConfig({
    build: {
        lib: {
            name: 'svelteWebComponents',
            entry: 'src/main.js',
            formats: ['iife'],
            fileName: 'llm'
        },
        minify: false
    },
    plugins: [svelte()],
    resolve: {
        alias: {
            $aesir: path.resolve('../../src/lib/aesir')
        }
    }
});
