<script>
    import { AesirButton, AesirIcon, AesirDropdown, AesirTextarea } from '$aesir/src';

    let { value = $bindable(''), onsubmit, onselect, openContext, addFiles, models, model, autofocus = false, typeToFocus = false } = $props();
    let composer;
    let fileInput;

    const attachmentOptions = [
        { value: 'context', label: 'Add context', icon: 'layers' },
        { value: 'upload', label: 'Upload files', icon: 'upload' }
    ];

    const modelItems = $derived(models.map((item) => ({ ...item, role: 'menuitemradio', checked: item.value === model })));
    const modelLabel = $derived(models.find((item) => item.value === model)?.label);

    const attachment = (option) => {
        if (option.value === 'upload') {
            try {
                fileInput.showPicker();
            } catch {
                fileInput.click();
            }
        } else openContext();
    };

    const submit = (event) => {
        event.preventDefault();
        if (value.trim()) onsubmit?.(value.trim());
    };

    const submitFromKeyboard = (event) => {
        if (event.key !== 'Enter' || event.shiftKey || event.isComposing) return;
        event.preventDefault();
        if (value.trim()) event.currentTarget.form?.requestSubmit();
    };

    const focusWhenTyping = (event) => {
        if (
            !typeToFocus ||
            document.documentElement.dataset.overlayOpen === 'true' ||
            event.defaultPrevented ||
            event.isComposing ||
            event.metaKey ||
            event.ctrlKey ||
            event.altKey ||
            event.key.length !== 1
        )
            return;
        const target = event.target;
        if (target instanceof HTMLElement && (target.matches('input, textarea, select') || target.isContentEditable)) return;

        const textarea = composer?.querySelector('textarea');
        if (!textarea) return;
        event.preventDefault();
        value += event.key;
        textarea.focus();
        queueMicrotask(() => textarea.setSelectionRange(value.length, value.length));
    };
</script>

<svelte:window onkeydown={focusWhenTyping} />

<form bind:this={composer} class="llm-composer" onsubmit={submit}>
    <input
        bind:this={fileInput}
        type="file"
        multiple
        class="llm-composer__file"
        onchange={(event) => {
            addFiles(event.currentTarget.files);
            event.currentTarget.value = '';
        }}
    />
    <AesirTextarea bind:value aria-label="Message" placeholder="Ask anything…" rows={2} resize="auto" {autofocus} onkeydown={submitFromKeyboard} />
    <div class="llm-composer__toolbar">
        <div class="llm-composer__tools">
            <AesirDropdown items={attachmentOptions} align="start" placement="top" label="Attachments" onselect={(item) => attachment(item)}>
                {#snippet trigger(props)}
                    <AesirButton {...props} type="button" variant="ghost" size="icon-sm" aria-label="Add attachments">
                        <AesirIcon name="plus" size={16} />
                    </AesirButton>
                {/snippet}
                {#snippet itemContent({ item })}
                    <AesirIcon name={item.icon} size={14} />
                    <span>{item.label}</span>
                {/snippet}
            </AesirDropdown>
            {#if models.length}
                <AesirDropdown items={modelItems} class="model-picker" placement="top" align="start" label="Choose model" {onselect}>
                    {#snippet trigger(props)}
                        <AesirButton
                            {...props}
                            class="model-picker__button"
                            type="button"
                            variant="ghost"
                            size="sm"
                            aria-label={`Choose model: ${modelLabel}`}
                        >
                            <span class="model-picker__label">{modelLabel}</span>
                            <AesirIcon name="chevron-down" size={14} />
                        </AesirButton>
                    {/snippet}
                </AesirDropdown>
            {/if}
        </div>
        <div class="llm-composer__submit">
            <AesirButton type="submit" variant="accent" size="icon-sm" aria-label="Send message" disabled={!value.trim()}>
                <AesirIcon name="arrow-right" size={16} />
            </AesirButton>
        </div>
    </div>
</form>

<style>
    .llm-composer {
        position: relative;
        width: 100%;
        padding: var(--ds-spacing-2);
        border: var(--ds-spacing-px) solid var(--ds-border);
        border-radius: var(--ds-radius-lg);
        background: var(--ds-background);
        transition:
            border-color var(--ds-motion-duration-fast) var(--ds-motion-easing-subtle),
            box-shadow var(--ds-motion-duration-fast) var(--ds-motion-easing-subtle);
    }

    .llm-composer__file {
        position: absolute;
        left: -9999px;
        top: 0;
        width: 1px;
        height: 1px;
        opacity: 0;
        border: 0;
        padding: 0;
        margin: 0;
        overflow: hidden;
    }

    .llm-composer :global(textarea) {
        min-height: var(--ds-spacing-12);
        max-height: var(--ds-spacing-40);
        overflow-y: auto;
        padding: var(--ds-spacing-2);
        border: 0;
        background: transparent;
        box-shadow: none;
        scrollbar-color: var(--ds-border-hover) transparent;
        scrollbar-width: thin;
    }

    .llm-composer :global(textarea::-webkit-scrollbar) {
        width: var(--ds-spacing-2);
    }

    .llm-composer :global(textarea::-webkit-scrollbar-track) {
        background: transparent;
    }

    .llm-composer :global(textarea::-webkit-scrollbar-thumb) {
        border: var(--ds-spacing-0-5) solid transparent;
        border-radius: var(--ds-radius-full);
        background: var(--ds-border-hover);
        background-clip: padding-box;
    }

    .llm-composer__toolbar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: var(--ds-spacing-2);
        padding: var(--ds-spacing-1) var(--ds-spacing-1) 0 var(--ds-spacing-2);
    }

    .llm-composer__tools {
        display: flex;
        align-items: center;
        gap: var(--ds-spacing-1);
        flex: 1;
        min-width: 0;
    }

    .llm-composer__submit {
        display: flex;
        align-items: center;
        gap: var(--ds-spacing-1);
        flex-shrink: 0;
    }

    :global(.model-picker) {
        display: inline-flex;
        align-items: center;
        gap: var(--ds-spacing-1);
        max-width: 100%;
        min-width: 0;
        overflow: hidden;
    }

    :global(.model-picker svg) {
        flex-shrink: 0;
    }

    .model-picker__button {
        overflow: hidden;
    }

    .model-picker__label {
        min-width: 0;
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
    }

    @media (prefers-reduced-motion: reduce) {
        .llm-composer {
            transition-duration: var(--ds-motion-duration-instant);
        }
    }
</style>
