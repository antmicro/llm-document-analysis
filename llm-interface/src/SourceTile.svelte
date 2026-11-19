<script>
    import { getPageThumbnail } from './pdfThumbnails';

    let { url, page, bbox, href } = $props();

    let state = $state('loading');
    let src = $state('');

    $effect(() => {
        let cancelled = false;
        state = 'loading';
        src = '';
        if (!url) {
            state = 'error';
            return;
        }
        getPageThumbnail(url, page, bbox)
            .then((dataUrl) => {
                if (cancelled) return;
                src = dataUrl;
                state = 'ready';
            })
            .catch((err) => {
                if (cancelled) return;
                console.warn('[SourceTile] thumbnail failed', { url, page, bbox, err: String((err && err.message) || err) });
                state = 'error';
            });
        return () => {
            cancelled = true;
        };
    });
</script>

<a class="source-tile" href={href} target="_blank" rel="noopener noreferrer" title="Open page {page}">
    <span class="source-tile__frame" class:is-loading={state === 'loading'} class:is-error={state === 'error'}>
        {#if state === 'ready'}
            <img src={src} alt="Page {page} preview" />
        {:else if state === 'loading'}
            <span class="source-tile__skeleton"></span>
        {:else}
            <span class="source-tile__fallback">p{page}</span>
        {/if}
    </span>
    <span class="source-tile__caption">page {page}</span>
</a>

<style>
    .source-tile {
        display: inline-flex;
        flex: 0 0 auto;
        flex-direction: column;
        align-items: center;
        gap: var(--ds-spacing-1, 4px);
        text-decoration: none;
        color: inherit;
    }
    .source-tile__frame {
        width: 104px;
        height: 134px;
        border: 1px solid var(--ds-border, #252527);
        border-radius: 6px;
        background: #ffffff;
        overflow: hidden;
        display: flex;
        align-items: center;
        justify-content: center;
        box-shadow: 0 1px 2px rgba(0, 0, 0, 0.18);
    }
    .source-tile__frame img {
        width: 100%;
        height: 100%;
        object-fit: contain;
        display: block;
    }
    .source-tile__skeleton {
        width: 100%;
        height: 100%;
        background: linear-gradient(100deg, #e9e9ea 30%, #f4f4f5 50%, #e9e9ea 70%);
        background-size: 200% 100%;
        animation: source-tile-shimmer 1.2s ease-in-out infinite;
    }
    .source-tile__fallback {
        color: #555;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .source-tile__caption {
        font-size: 0.72rem;
        color: var(--ds-text-muted, #9a9a9e);
    }
    @keyframes source-tile-shimmer {
        0% {
            background-position: 200% 0;
        }
        100% {
            background-position: -200% 0;
        }
    }
</style>
