<svelte:options customElement="llm-interface" />

<script>
    import { tick } from 'svelte';
    import DOMPurify from 'dompurify';
    import { AesirButton, AesirDialog, AesirDropdown, AesirInput, AesirIcon, AesirScrollArea, AesirSidebar } from '$aesir/src';
    import Ellipsis from '@lucide/svelte/icons/ellipsis';
    import ThumbsDown from '@lucide/svelte/icons/thumbs-down';
    import ThumbsUp from '@lucide/svelte/icons/thumbs-up';
    import Copy from '@lucide/svelte/icons/copy';
    import Check from '@lucide/svelte/icons/check';
    import { onDestroy } from 'svelte';
    import { marked } from 'marked';
    import { get } from 'svelte/store';
    import Composer from './Composer.svelte';
    import SearchWindow from './SearchWindow.svelte';
    import SourceTile from './SourceTile.svelte';
    import { chatContext, chatFiles, chatHistory, chatList, Session, LLMApi } from './llmchat';

    let {
        UserIcon,
        AntmicroIcon,
        devices,
        apiRootUrl,
        gotoDevice,
        addDeviceToContext = onSelection,
        onContextAdd,
        availableDevices,
        username,
        autofocus = false,
        typeToFocus = false
    } = $props();

    const NEW_CHAT_NAME = 'New chat';
    const LAST_CHAT_KEY = 'llm-interface:last-chat';

    let api = $state();

    let chats = $state(get(chatList) ?? []);
    $effect(() =>
        chatList.subscribe((v) => {
            chats = v ?? [];
        })
    );
    const sections = $derived([
        {
            title: 'Recent chats',
            items: chats.map((chat) => ({ id: chat.id, label: chat.name }))
        }
    ]);
    const currentTitle = $derived(chats.find((c) => c.id === selectedChat)?.name);
    let expanded = $state(['growth']);
    let renameOpen = $state(false);
    let renameTarget = $state(null);
    let renameValue = $state('');
    let addContextOpen = $state(false);

    const searchableDevices = $derived(
        (availableDevices ?? []).map((name) => ({
            id: name,
            name,
            image: devices?.[name]?.image
        }))
    );

    const handleAddContext = () => {
        if (onContextAdd) {
            onContextAdd();
        } else {
            addContextOpen = true;
        }
    };

    let urls = $state([]);
    let selectedChat = $state('');
    let input = $state('');
    let feedback = $state('');
    let collapsed = $state(false);
    let currentMessage = $state('');
    let phase = $state('complete');
    let conversationViewport = $state();
    let nextMessageId = 0;
    let copiedMessage = $state(null);
    let filesOpen = $state(false);
    const conversationFiles = $derived([]);
    const hasActivity = $derived(($chatHistory?.length ?? 0) > 0 || phase === 'uploading');
    const messageContexts = $derived([]);
    const contextEntries = $derived(($chatContext ?? []).filter(Boolean));
    let copyTimer;

    let models = $state([]);
    let selectedModel = $state('');

    $effect(async () => {
        if (!apiRootUrl) return;
        if (!username) return;
        if (api) return;

        chatList.set([]);

        const session = await Session.requestNewSession(apiRootUrl, username);
        api = new LLMApi({ apiRootUrl, username, session });

        const components = await api.getDeviceList();
        availableDevices = components.map((component) => component.name);
        urls = new Map(components.map((component) => [component.name, component.url]));

        await api.getSupportedFileTypes();

        const modelNames = await api.getModelList();
        models = modelNames
            .filter((model) => !model.includes('openai'))
            .map((model) => ({
                label: model,
                value: model
            }));
        selectedModel = models[0]?.value ?? '';

        const userChats = await api.getUserChatList();
        chatList.set(userChats);

        const lastChat = sessionStorage.getItem(LAST_CHAT_KEY);
        if (userChats.some((chat) => chat.id === lastChat)) {
            await switchChat(lastChat);
        } else {
            await createNewChat();
        }
    });

    function selectChat(chatId) {
        selectedChat = chatId;
        sessionStorage.setItem(LAST_CHAT_KEY, chatId);
    }

    async function createNewChat() {
        chatContext.set([]);
        chatFiles.set([]);
        chatHistory.set([]);
        selectedModel = models[0]?.value ?? '';

        const chat = await api.newChat();
        selectChat(chat.id);

        chatList.update((curr) => curr.map((c) => ({ ...c, selected: false })));
        chatList.update((curr) => [
            {
                id: chat.id,
                name: NEW_CHAT_NAME,
                timestamp: new Date().toLocaleDateString('en-CA'),
                selected: true
            },
            ...(curr || [])
        ]);
        return chat;
    }

    async function switchChat(chatId) {
        selectChat(chatId);
        chatList.update((curr) => curr.map((c) => ({ ...c, selected: c.id === chatId })));
        const chatContent = await api.getChatContent(chatId);

        const newChatHistory = [];
        for (const entry of chatContent?.history) {
            newChatHistory.push({
	    	id: nextMessageId++,
                type: 'user',
                response: entry.prompt
            });
            newChatHistory.push({
	    	id: nextMessageId++,
                type: 'agent',
                response: entry.response,
                references: entry.references
            });
        }
        chatHistory.set(newChatHistory);

        const newChatContext = [];
        for (const entry of chatContent?.components) {
            const selectedDevice = devices[entry] ?? { id: entry, name: entry };
            newChatContext.push(selectedDevice);
            chatHistory.update((curr) => [...(curr || []), { id: nextMessageId++, type: 'context-update', device: selectedDevice }]);
        }
        chatContext.set(newChatContext);

        const newChatFiles = [];
        for (const entry of chatContent?.documents) {
            newChatFiles.push(entry);
            chatHistory.update((curr) => [...(curr || []), { id: nextMessageId++, type: 'document-upload', document: entry.name }]);
        }
        chatFiles.set(newChatFiles);

        selectedModel = chatContent?.model ?? models[0]?.value ?? '';
        api.chat = { id: chatId };
    }

    async function switchModel(model) {
        await api.switchModel(model.value);
        selectedModel = model.value;
    }

    async function removeChat(chat) {
        const contextStatus = await api.removeChat(chat.id);

        if (chat.selected) {
            const newChatId = get(chatList)[0].id;
            switchChat(newChatId);
        }

        chatList.update((curr) => curr.filter((entry) => entry.id != chat.id));
    }

    function addToChatHistory(text, type, pending = false) {
    	const id = nextMessageId++;
        chatHistory.update((curr) => [
            ...(curr || []),
            {
	    	id: id,
                type: type,
                response: text,
		pending: pending
            }
        ]);

	return id;
    }

    function updateMessage(id, changes) {
        chatHistory.update((curr) => curr.map((m) => (m.id === id ? { ...m, ...changes } : m)));
    }

    async function addFiles(files) {
        const newFiles = Array.from(files ?? []);
        if (newFiles.length === 0) return;

        phase = 'uploading';
        const contextStatus = await api.uploadFiles(newFiles);

        if (contextStatus?.type == 'error') {
            alert(contextStatus.message);
            console.log('[llm] uploading files failed', contextStatus);
            phase = 'complete';
            return;
        }

        const actions = Array.isArray(contextStatus?.file_actions) ? contextStatus.file_actions : [];
        const fileData = actions.filter((file) => file.code < 2000).map((file) => ({ name: file.name, doc_id: file.doc_id }));

        chatFiles.update((curr) => [...(curr || []), ...fileData]);
        for (const file of actions) {
            chatHistory.update((curr) => [...(curr || []), { type: 'document-upload', document: file.name }]);
        }

        console.log('[llm] ... files uploaded successfully');
        phase = 'complete';
    }

    async function removeFile(selectedFile) {
        const contextStatus = await api.removeFile(selectedFile.doc_id);

        if (contextStatus.type == 'error') {
            alert(contextStatus.message);
            console.log('[llm] removing file failed', contextStatus);
            return;
        }

        chatFiles.update((curr) => curr.filter((entry) => entry.doc_id != selectedFile.doc_id));
    }

    async function submitPrompt(promptText) {
        input = '';
        return api.streamedResponse(promptText);
    }

    async function submitCommand(promptText) {
        input = '';
        return api.immediateResponse(promptText);
    }

    async function removeDevice(selectedDevice) {
        if (selectedDevice?.id) {
            const contextStatus = await api.removeDeviceFromContext(selectedDevice.id);

            if (contextStatus.type == 'error') {
                alert(contextStatus.message);
                console.log('[llm] removing device failed', contextStatus);
                return;
            }
        }

        chatContext.update((curr) =>
            curr.filter((entry) => entry && (entry.id ?? entry.name) != (selectedDevice.id ?? selectedDevice.name))
        );
    }

    const formatSources = (sources, context) => {
        if (!sources || Object.keys(sources).length === 0) {
            return '';
        }
        let sourcesString = ' ---\n\n ### Sources:';
        for (const document of Object.values(sources)) {
            const referencedDevice = document['components'].filter((item) => availableDevices.includes(item))[0];
            for (const paragraph of document['references']) {
                sourcesString += reference(referencedDevice, paragraph);
            }
        }
        return sourcesString;
    };

    const reference = (referencedDevice, paragraph) => {
        const name = devices[referencedDevice] ? devices[referencedDevice].name : referencedDevice;
        const hyperlink = `[page ${paragraph.page}](${datasheetPageUrl(urls.get(referencedDevice), paragraph.page, paragraph.bbox)})`;
        return ` \n * **${name}** > ${hyperlink}`;
    };

    const uploadedDocumentUrl = (docId) => {
        const chatId = api?.chat?.id;
        if (!apiRootUrl || !chatId) return '';
        const params = new URLSearchParams({ chat_id: chatId, document_id: String(docId) });
        return `${apiRootUrl}/session/get_document_file?${params}`;
    };

    const buildSourceGroups = (references) => {
        if (!references) return [];
        const groups = [];
        for (const [docId, document] of Object.entries(references)) {
            const tiles = (url, mode) =>
                (document.references ?? []).map((paragraph) => {
                    const page = Math.max(1, paragraph.page ?? 1);
                    let href;
                    if (mode === 'datasheet') href = datasheetPageUrl(url, page, paragraph.bbox);
                    else if (mode === 'zoom') href = `${url}#${pageZoomHash(page, paragraph.bbox)}`;
                    else href = `${url}#page=${page}`;
                    return { page, bbox: paragraph.bbox, href };
                });

            const device = (document.components ?? []).find((item) => availableDevices.includes(item));
            if (device) {
                const url = urls.get(device);
                const name = devices[device]?.name ?? device;
                groups.push({ device, name, url, tiles: tiles(url, 'datasheet') });
                continue;
            }

            const uploaded = ($chatFiles ?? []).find((file) => String(file.doc_id) === String(docId));
            if (uploaded || !(document.components ?? []).length) {
                const url = uploadedDocumentUrl(docId);
                if (!url) continue;
                const name = document.name ?? uploaded?.name ?? 'Uploaded document';
                groups.push({ device: `document:${docId}`, name, url, tiles: tiles(url, 'zoom') });
            }
        }
        return groups;
    };

    const sendMessage = async () => {
        let lastAgentMessageId = null;
        try {
            phase = 'thinking';
            addToChatHistory(input, 'user');

            if (input[0] === '/') {
                const res = await submitCommand(`${input}`);
                if (res.status != 200) {
                    addToChatHistory('An error occurred while generating the response', 'agent');
                } else {
                    const content = await res.json();
                    lastAgentMessageId = addToChatHistory(content.response, 'agent', true);
                }
            } else {
                console.log('[llm] Submitting prompt', input);
                const prompt = input;
                const res = await submitPrompt(prompt);
                if (res.status != 200) {
                    addToChatHistory('An error occurred while generating the response', 'agent');
                } else {
                    const chatId = api.chat.id;
                    chatList.update((curr) =>
                        curr.map((c) => (c.id === chatId && c.name === NEW_CHAT_NAME ? { ...c, name: prompt } : c))
                    );
                    phase = 'answering';
                    let currentReferences = {};

                    const reader = res.body.getReader();
                    const decoder = new TextDecoder();
                    let buffer = '';

                    const processLine = (line) => {
                        if (!line.trim()) return;
                        const chunk = JSON.parse(line);
                        if (currentMessage == '') {
                            lastAgentMessageId = addToChatHistory('', 'agent', true);
                        }
                        if (chunk.type === 'text') {
                            currentMessage += chunk.data;
                        } else if (chunk.type === 'sources') {
                            currentReferences = chunk.data;
                        }
                    };

                    while (true) {
                        const { done, value } = await reader.read();
                        if (done) break;

                        buffer += decoder.decode(value, { stream: !done });

                        const lines = buffer.split('\n');
                        buffer = lines.pop();

                        for (const line of lines) {
                            processLine(line);
                        }

                        chatHistory.update((curr) => {
                            const updated = [...curr];
                            updated[updated.length - 1].response = currentMessage;
                            updated[updated.length - 1].references = currentReferences;
                            return updated;
                        });
                    }

                    if (buffer.trim()) {
                        processLine(buffer);
                        chatHistory.update((curr) => {
                            const updated = [...curr];
                            updated[updated.length - 1].response = currentMessage;
                            updated[updated.length - 1].references = currentReferences;
                            return updated;
                        });
                    }
                }
            }
        } finally {
	    if (lastAgentMessageId !== null) {
	        updateMessage(lastAgentMessageId, { pending: false });
	    }
            phase = 'complete';
            currentMessage = '';
        }
    };

    const copyMessage = async (message, id) => {
        try {
            await navigator.clipboard.writeText(message);
            copiedMessage = id;
            clearTimeout(copyTimer);
            copyTimer = setTimeout(() => (copiedMessage = null), 1600);
        } catch {
            copiedMessage = null;
        }
    };

    async function submitFeedback(feedbackBoolean) {
        api.feedback(feedbackBoolean);
        feedback = feedbackBoolean ? 'positive' : 'negative';
    }

    async function onSelection(selectedDevice) {
        if (!selectedDevice || $chatContext.some((c) => c && c.id == selectedDevice.id)) return;

        const contextStatus = await api.addDeviceToContext(selectedDevice.id);

        if (contextStatus.type == 'error') {
            alert(contextStatus.message);
            console.log('[llm] adding device failed', contextStatus);
            return;
        }

        chatContext.update((curr) => [...(curr || []), { ...selectedDevice, ...contextStatus }]);
        chatHistory.update((curr) => [...(curr || []), { type: 'context-update', device: selectedDevice }]);

        console.log('[llm] ... device added to context successfully');
    }

    const escapeHtml = (value) => value.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');

    const pageZoomHash = (page, bbox) => {
        let hash = `page=${page}`;
        if (bbox) {
            const width = bbox.right - bbox.left;
            if (width > 0) {
                const scale = Math.round(Math.min(400, Math.max(100, (420 / width) * 100)));
                const x = Math.round(Math.min(bbox.left, bbox.right) * 100) / 100;
                const y = Math.round(Math.max(bbox.top, bbox.bottom) * 100) / 100;
                hash += `&zoom=${scale},${x},${y}`;
            }
        }
        return hash;
    };

    const datasheetPageUrl = (url, page, bbox) => {
        try {
            const parsed = new URL(url);
            if (!parsed.pathname.toLowerCase().endsWith('.pdf')) return parsed.toString();
            parsed.hash = pageZoomHash(page, bbox);
            return parsed.toString();
        } catch {
            return url;
        }
    };

    marked.use({
        breaks: true,
        mangle: false,
        headerIds: false,
        renderer: {
            link: (href, title, text) =>
                `<a class="inline item-link" href="${escapeHtml(href)}" target="_blank" rel="noopener noreferrer">${text}</a>`
        }
    });

    onDestroy(() => {
        clearTimeout(copyTimer);
    });

    const lastMessageReferences = $derived($chatHistory.at(-1)?.references);

    $effect.pre(() => {
        phase;
        currentMessage;
        lastMessageReferences;

        const viewport = conversationViewport;
        if (!viewport) return;

        const atBottom = viewport.scrollHeight - viewport.scrollTop - viewport.clientHeight < 10;

        tick().then(() => {
            if (atBottom) viewport.scrollTop = viewport.scrollHeight;
        });
    });
</script>

<div class="llm-workspace">
    <AesirSidebar
        class="llm-sidebar"
        title="Chats"
        label="AI workspace navigation"
        variant="app"
        mode="responsive"
        mobileTrigger="header"
        width={264}
        minWidth={224}
        maxWidth={400}
        resizable
        collapsible
        collapseTrigger="external"
        {sections}
        bind:value={selectedChat}
        bind:expanded
        bind:collapsed
        onselect={(item) => switchChat(item.id)}
        sticky={false}
    >
        {#snippet header()}
            <div class="new-chat-action">
                <AesirButton variant="outline" width="full" onclick={() => createNewChat()}
                    ><AesirIcon name="plus" size={16} />New chat</AesirButton
                >
            </div>
        {/snippet}
        {#snippet headerActions()}
            <AesirButton
                variant={filesOpen ? 'secondary' : 'ghost'}
                size="icon-sm"
                aria-label={filesOpen ? 'Close files' : 'Open files'}
                aria-expanded={filesOpen}
                onclick={() => (filesOpen = !filesOpen)}
            >
                <AesirIcon name="folder" size={16} />
            </AesirButton>
        {/snippet}
        {#snippet itemActions(item)}
            {#if item.items}
                <AesirButton variant="ghost" size="icon-sm" aria-label={`New chat in ${item.label}`} onclick={() => newChat(item)}
                    ><AesirIcon name="plus" size={14} /></AesirButton
                >
            {:else}
                <AesirDropdown
                    label="Chat actions"
                    items={[
                        { value: 'rename', label: 'Rename' },
                        { value: 'remove', label: 'Remove', variant: 'destructive' }
                    ]}
                    onselect={(action) => {
                        if (action.value === 'remove') removeChat(item);
                        else {
                            renameTarget = item;
                            renameValue = item.label;
                            renameOpen = true;
                        }
                    }}
                >
                    {#snippet trigger(props)}<AesirButton {...props} variant="ghost" size="icon-sm" aria-label={`Actions for ${item.label}`}
                            ><AesirIcon icon={Ellipsis} size={14} /></AesirButton
                        >{/snippet}
                </AesirDropdown>
            {/if}
        {/snippet}
    </AesirSidebar>

    <section class="conversation" aria-labelledby="conversation-title">
        <header class="conversation__header">
            <div class="conversation__title">
                <AesirButton
                    class="desktop-sidebar-toggle"
                    variant="outline"
                    size="icon-sm"
                    aria-label={collapsed ? 'Show sidebar' : 'Hide sidebar'}
                    aria-expanded={!collapsed}
                    onclick={() => (collapsed = !collapsed)}
                >
                    <AesirIcon name={collapsed ? 'panel-left-open' : 'panel-left-close'} size={16} />
                </AesirButton>
                <span id="conversation-title">{currentTitle}</span>
            </div>
            <AesirButton
                variant={filesOpen ? 'secondary' : 'ghost'}
                size="icon-sm"
                aria-label={filesOpen ? 'Close files' : 'Open files'}
                aria-expanded={filesOpen}
                onclick={() => (filesOpen = !filesOpen)}
            >
                <AesirIcon name="folder" size={16} />
            </AesirButton>
        </header>

        <div class="conversation__main" class:conversation__main--new={!hasActivity}>
            {#if hasActivity}
                <AesirScrollArea class="conversation-scroll" bind:viewportRef={conversationViewport}>
                    <div class="conversation__thread">
                        {#each $chatHistory as msg}
                            {#if msg.type == 'context-update'}
                                {#if msg.device}
                                    <div class="user-message-row">
                                        <button onclick={() => gotoDevice?.(msg.device)} class="btn-gray context-block">
                                            <AesirIcon name="layers" size={16} />
                                            <span>{msg.device.name ?? msg.device.id}</span>
                                        </button>
                                    </div>
                                {/if}
                            {:else if msg.type == 'document-upload'}
                                <div class="user-message-row">
                                    <button class="btn-gray context-block">
                                        <AesirIcon name="upload" size={16} />
                                        <span>{msg.document}</span>
                                    </button>
                                </div>
                            {:else if msg.type == 'user'}
                                <div class="user-message-row">
                                    <div class:user-message--generated={msg.response} class="user-message">{msg.response}</div>
				    <div class="message-toolbar">
				        <AesirButton
				    	    variant="ghost"
				    	    size="icon-sm"
				    	    aria-label="Copy message"
				    	    onclick={() => copyMessage(msg.response ?? '', msg.id)}
				        >
				    	    <AesirIcon icon={copiedMessage === msg.id ? Check : Copy} size={15} />
				        </AesirButton>
				    </div>
                                </div>
                            {:else}
                                <article class="assistant-message" aria-live="polite">
                                    <div>{@html DOMPurify.sanitize(marked(msg.response ?? ''))}</div>
                                    {#if msg.references}
                                        {@const groups = buildSourceGroups(msg.references)}
                                        {#if groups.length}
                                            <div class="sources">
                                                <h4 class="sources__heading">Sources</h4>
                                                {#each groups as group, gi (group.device + '::' + gi)}
                                                    <div class="sources__group">
                                                        <button class="sources__device" onclick={() => gotoDevice?.({ id: group.device, name: group.name })}>
                                                            {group.name}
                                                        </button>
                                                        <div class="sources__tiles">
                                                            {#each group.tiles as tile, i (i)}
                                                                <SourceTile url={group.url} page={tile.page} bbox={tile.bbox} href={tile.href} />
                                                            {/each}
                                                        </div>
                                                    </div>
                                                {/each}
                                            </div>
                                        {/if}
                                    {/if}
				    {#if !msg.pending}
				        <div class="message-toolbar">
				            <AesirButton
				                variant="ghost"
				                size="icon-sm"
				                aria-label="Copy message"
				                onclick={() => copyMessage(msg.response ?? '', msg.id)}
				            >
				                <AesirIcon icon={copiedMessage === msg.id ? Check : Copy} size={15} />
				            </AesirButton>
                                            <AesirButton
					    	class="feedback-button"
                                                variant="ghost"
                                                size="icon-sm"
                                                aria-label="Helpful"
                                                aria-pressed={feedback === 'positive'}
                                                onclick={() => submitFeedback(true)}
                                            >
                                                <AesirIcon icon={ThumbsUp} size={15} />
                                            </AesirButton>
                                            <AesirButton
					    	class="feedback-button"
                                                variant="ghost"
                                                size="icon-sm"
                                                aria-label="Not helpful"
                                                aria-pressed={feedback === 'negative'}
                                                onclick={() => submitFeedback(false)}
                                            >
                                                <AesirIcon icon={ThumbsDown} size={15} />
                                            </AesirButton>

				        </div>
				    {/if}
                                </article>
                            {/if}
                        {/each}
                        {#if phase === 'thinking' || (phase === 'answering' && currentMessage === '')}
                            <div class="thinking">
                                <span class="thinking__dot"></span>
                                <span>Thinking…</span>
                            </div>
                        {:else if phase === 'uploading'}
                            <div class="thinking">
                                <span class="thinking__dot"></span>
                                <span>Uploading file…</span>
                            </div>
			{/if}
                    </div>
                </AesirScrollArea>
            {/if}
            <div class="conversation__composer">
                {#if !hasActivity}
                    <div class="welcome-title">
                        <h1>What would you like to explore?</h1>
                    </div>
                {/if}
                <Composer
                    bind:value={input}
                    onsubmit={sendMessage}
                    onselect={switchModel}
                    openContext={handleAddContext}
                    {addFiles}
                    {models}
                    model={selectedModel}
                    {autofocus}
                    typeToFocus={typeToFocus && !renameOpen}
                />
            </div>
        </div>
    </section>
    <aside
        class="files-drawer"
        data-open={filesOpen || undefined}
        aria-label="Conversation files and context"
        aria-hidden={!filesOpen}
        inert={!filesOpen}
    >
        <header>
            <strong>Conversation resources</strong>
        </header>
        <section class="files-section" aria-labelledby="conversation-files-title">
            <h3 id="conversation-files-title">Files</h3>
            {#if $chatFiles?.length}
                <ul>
                    {#each $chatFiles as file, fi (file.id ?? fi)}
                        <li class="context-resource">
                            <span><AesirIcon name="file" size={14} />{file.name}</span>
                            <AesirButton
                                variant="ghost"
                                size="icon-sm"
                                aria-label="Remove file"
                                onclick={(e) => {
                                    e.stopPropagation();
                                    removeFile(file);
                                }}><AesirIcon name="x" size={14} /></AesirButton
                            >
                        </li>
                    {/each}
                </ul>
            {:else}<p class="files-empty">No files in this conversation yet.</p>{/if}
        </section>
        <section class="files-section" aria-labelledby="conversation-context-title">
            <h3 id="conversation-context-title">Context</h3>
            {#if contextEntries.length}
                <ul>
                    {#each contextEntries as device, index ((device?.id ?? device?.name ?? 'device') + '::' + index)}
                        <li class="context-resource" onclick={() => gotoDevice?.(device)}>
                            <span>
                                {#if device?.image}<img src={device.image} alt="" />{:else}<AesirIcon name="file" size={14} />{/if}
                                {device?.name ?? device?.id}
                            </span>
                            <AesirButton
                                variant="ghost"
                                size="icon-sm"
                                aria-label="Remove device"
                                onclick={(e) => {
                                    e.stopPropagation();
                                    removeDevice(device);
                                }}><AesirIcon name="x" size={14} /></AesirButton
                            >
                        </li>
                    {/each}
                </ul>
            {:else}<p class="files-empty">No context attached to this conversation.</p>{/if}
        </section>
    </aside>
</div>

<AesirDialog bind:open={renameOpen} title="Rename chat">
    <form
        onsubmit={(event) => {
            event.preventDefault();
            if (renameTarget && renameValue.trim()) {
                renameTarget.label = renameValue.trim();
                renameOpen = false;
            }
        }}
    >
        <AesirInput aria-label="Chat name" bind:value={renameValue} />
        <div class="rename-actions">
            <AesirButton type="button" variant="outline" onclick={() => (renameOpen = false)}>Cancel</AesirButton>
            <AesirButton
                type="submit"
                disabled={!renameValue.trim()}
                onclick={() => (chats.find((c) => c.id === renameTarget.id).name = renameValue.trim())}
            >
                Save
            </AesirButton>
        </div>
    </form>
</AesirDialog>

<SearchWindow
    bind:open={addContextOpen}
    devices={searchableDevices}
    placeholder="Select a device to add to the LLM context"
    onSelection={(device) => addDeviceToContext(device)}
/>

<style lang="scss">
    $desktop-input-height: 154px;
    $mobile-input-height: 124px;
    $llm-interface-height: var(--llm-interface-height, calc(100dvh - var(--llm-interface-top-offset, 0px)));

    :global(llm-interface) {
        display: block;
        width: 100%;
        height: $llm-interface-height;
    }

    .project-picker-label {
        display: block;
        max-width: min(28vw, var(--ds-spacing-40));
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
    }
    .message-context {
        display: flex;
        gap: var(--ds-spacing-2);
        max-width: 100%;
        overflow-x: auto;
        padding-block: var(--ds-spacing-2);
    }
    .message-context :global(.aesir-badge) {
        flex-shrink: 0;
    }
    .message-context img {
        width: var(--ds-spacing-5);
        height: var(--ds-spacing-5);
        object-fit: contain;
    }
    .welcome-title {
        display: flex;
        align-items: center;
        justify-content: center;
        gap: var(--ds-spacing-1);
        flex-wrap: wrap;
        min-height: var(--ds-spacing-9);
    }
    .welcome-title h1 {
        margin: 0;
        font-size: inherit;
        font-weight: inherit;
    }
    .rename-actions {
        display: flex;
        justify-content: flex-end;
        gap: var(--ds-spacing-2);
        margin-top: var(--ds-spacing-4);
    }
    .conversation__main--new {
        justify-content: center;
        overflow-y: auto;
    }
    .welcome-title {
        margin: 0 0 var(--ds-spacing-6);
        text-align: center;
        font-size: var(--ds-font-size-xl);
        font-weight: 400;
        line-height: 1.2;
    }
    .llm-workspace {
        position: relative;
        display: flex;
        width: 100%;
        min-width: 0;
        height: 100%;
        overflow: hidden;
        background: var(--ds-background);
        --aesir-sidebar-height: 100%;
    }

    :global(.llm-sidebar) {
        height: 100%;
    }

    .conversation {
        display: flex;
        min-width: 0;
        flex: 1;
        flex-direction: column;
        container-type: inline-size;
    }

    .conversation__header {
        display: flex;
        min-height: var(--ds-spacing-12);
        align-items: center;
        justify-content: space-between;
        gap: var(--ds-spacing-3);
        padding-inline: var(--ds-spacing-3);
        border-bottom: var(--ds-spacing-px) solid var(--ds-border);
        font-size: var(--ds-font-size-sm);
    }

    .files-drawer {
        position: absolute;
        inset: var(--ds-spacing-12) 0 0 auto;
        z-index: 3;
        width: min(20rem, 85%);
        min-width: 13rem;
        border-left: var(--ds-spacing-px) solid var(--ds-border);
        background: var(--ds-background);
        box-shadow: var(--ds-shadow-lg);
        visibility: hidden;
        transform: translateX(100%);
        transition:
            transform var(--ds-motion-duration-slow) var(--ds-motion-easing-out),
            visibility 0s linear var(--ds-motion-duration-slow);
    }
    .files-drawer[data-open] {
        visibility: visible;
        transform: translateX(0);
        transition-delay: 0s;
    }
    .files-drawer header,
    .files-drawer li,
    .files-drawer li span {
        display: flex;
        align-items: center;
        gap: var(--ds-spacing-2);
    }
    .files-drawer header {
        min-height: var(--ds-spacing-12);
        justify-content: space-between;
        padding-inline: var(--ds-spacing-3);
        border-bottom: var(--ds-spacing-px) solid var(--ds-border);
        font-size: var(--ds-font-size-sm);
    }
    .files-section {
        padding-block: var(--ds-spacing-3);
    }
    .files-section + .files-section {
        border-top: var(--ds-spacing-px) solid var(--ds-border);
    }
    .files-section h3 {
        margin: 0;
        padding: 0 var(--ds-spacing-4) var(--ds-spacing-2);
        color: var(--ds-foreground-muted);
        font-size: var(--ds-font-size-xs);
        font-weight: 500;
    }
    .files-drawer ul {
        display: grid;
        gap: var(--ds-spacing-1);
        margin: 0;
        padding: 0 var(--ds-spacing-2);
        list-style: none;
    }
    .files-drawer li {
        justify-content: space-between;
        min-width: 0;
        padding: var(--ds-spacing-2);
        border-radius: var(--ds-radius-md);
        font-size: var(--ds-font-size-xs);
    }
    .files-drawer li:hover {
        background: var(--ds-surface);
    }
    .files-drawer li span {
        min-width: 0;
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
    }
    .context-resource {
        cursor: pointer;
    }
    .context-resource img {
        width: var(--ds-spacing-6);
        height: var(--ds-spacing-6);
        flex: none;
        object-fit: contain;
    }
    .files-drawer small,
    .files-empty {
        color: var(--ds-foreground-muted);
        font-size: var(--ds-font-size-xxs);
    }
    .files-empty {
        padding: var(--ds-spacing-4);
    }

    .conversation__title {
        display: flex;
        min-width: 0;
        flex: 1;
        align-items: center;
        gap: var(--ds-spacing-2);
    }
    .conversation__title > span {
        min-width: 0;
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
    }
    .conversation__header > :global(button) {
        flex: none;
    }

    .conversation__main {
        display: flex;
        min-height: 0;
        flex: 1;
        flex-direction: column;
    }

    :global(.conversation-scroll) {
        flex: 1;
    }

    .conversation__thread {
        display: grid;
        width: min(85%, 58rem);
        min-width: 0;
        gap: var(--ds-spacing-6);
        margin-inline: auto;
        padding: var(--ds-spacing-8) var(--ds-spacing-6) var(--ds-spacing-12);
    }

    .conversation__thread > * {
        min-width: 0;
        overflow-wrap: break-word;
    }

    .assistant-message :global(pre),
    .assistant-message :global(code) {
        white-space: pre-wrap;
        word-break: break-word;
    }

    .user-message,
    .assistant-message :global(p) {
        margin: 0;
    }

    .user-message-row {
        display: grid;
        justify-items: end;
        gap: var(--ds-spacing-1);
    }

    .user-message {
        max-width: 85%;
        justify-self: end;
        padding: var(--ds-spacing-3) var(--ds-spacing-4);
        border-radius: var(--ds-radius-lg);
        background: var(--ds-surface);
        font-size: var(--ds-font-size-sm);
        line-height: var(--ds-font-line-height-base);
    }

    .user-message--generated {
        opacity: 1;
        transform: translateY(0) scale(1);
        transform-origin: bottom right;
        transition:
            opacity var(--ds-motion-duration-slow) var(--ds-motion-easing-out),
            transform var(--ds-motion-duration-slow) var(--ds-motion-easing-out);
    }

    .message-toolbar {
        display: flex;
        min-height: var(--ds-spacing-8);
        align-items: center;
        opacity: 0;
        pointer-events: none;
        transform: translateY(calc(var(--ds-spacing-1) * -1));
        transition:
            opacity var(--ds-motion-duration-fast) var(--ds-motion-easing-out),
            transform var(--ds-motion-duration-fast) var(--ds-motion-easing-out);
    }

    .user-message-row:focus-within .message-toolbar,
    .assistant-message:focus-within .message-toolbar {
        opacity: 1;
        pointer-events: auto;
        transform: translateY(0);
    }

    @media (hover: hover) and (pointer: fine) {
        .user-message-row:hover .message-toolbar,
        .assistant-message:hover .message-toolbar {
            opacity: 1;
            pointer-events: auto;
            transform: translateY(0);
        }
    }

    @media (hover: none), (pointer: coarse) {
        .message-toolbar {
            opacity: 1;
            pointer-events: auto;
            transform: none;
        }
    }

    .assistant-message {
        display: grid;
        gap: var(--ds-spacing-1);
        min-width: 0;
        font-size: var(--ds-font-size-sm);
        line-height: var(--ds-font-line-height-base);
        overflow-wrap: break-word;
    }

    .message-toolbar :global(.feedback-button[aria-pressed='true']) {
        color: var(--ds-accent);
        transition: color var(--ds-motion-duration-fast);
    }

    .sources {
        display: grid;
        gap: var(--ds-spacing-4);
        padding-top: var(--ds-spacing-3);
        border-top: 1px solid var(--ds-border, #252527);
    }
    .sources__heading {
        margin: 0;
        font-size: var(--ds-font-size-sm);
        font-weight: 600;
        color: var(--ds-text-muted, #9a9a9e);
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .sources__group {
        display: grid;
        min-width: 0;
        gap: var(--ds-spacing-2);
    }
    .sources__device {
        justify-self: start;
        padding: 0;
        border: 0;
        background: none;
        cursor: pointer;
        font: inherit;
        font-weight: 600;
        color: inherit;
    }
    .sources__device:hover {
        text-decoration: underline;
    }
    .sources__tiles {
        display: flex;
        flex-wrap: nowrap;
        min-width: 0;
        gap: var(--ds-spacing-3, 12px);
        overflow-x: auto;
        padding-bottom: var(--ds-spacing-2, 8px);
        scrollbar-width: thin;
    }
    .sources__tiles::-webkit-scrollbar {
        height: 6px;
    }
    .sources__tiles::-webkit-scrollbar-thumb {
        background: var(--ds-border, #3a3a3d);
        border-radius: 3px;
    }

    .streamed-response {
        white-space: pre-line;
    }

    .response-actions,
    .activity div {
        display: flex;
        align-items: center;
        gap: var(--ds-spacing-2);
    }

    .activity-item--generated {
        opacity: 1;
        transform: translateY(0);
        transition:
            opacity var(--ds-motion-duration-moderate) var(--ds-motion-easing-out),
            transform var(--ds-motion-duration-moderate) var(--ds-motion-easing-out);
    }

    .activity {
        display: grid;
        gap: var(--ds-spacing-2);
        color: var(--ds-foreground-muted);
        font-size: var(--ds-font-size-xs);
    }

    .thinking {
        display: flex;
        align-items: center;
        gap: var(--ds-spacing-2);
        color: var(--ds-foreground-muted);
        font-size: var(--ds-font-size-xs);
    }

    .thinking__dot {
        width: var(--ds-spacing-2);
        height: var(--ds-spacing-2);
        border-radius: var(--ds-radius-full);
        background: var(--ds-accent);
        animation: thinking-pulse calc(var(--ds-motion-duration-slow) * 4) var(--ds-motion-easing-in-out) infinite;
    }

    .response-actions {
        flex-wrap: wrap;
        min-height: var(--ds-spacing-8);
        color: var(--ds-foreground-muted);
        font-size: var(--ds-font-size-xs);
    }

    .response-actions :global([aria-pressed='true']) {
        background: var(--ds-accent-surface);
        color: var(--ds-accent-text-muted);
    }

    .response-actions :global([aria-pressed='true'] svg) {
        transform: scale(1.1);
    }

    .response-actions :global(svg) {
        transform: scale(1);
        transition: transform var(--ds-motion-duration-fast) var(--ds-motion-easing-out);
    }

    .conversation__composer {
        width: min(85%, 58rem);
        margin: 0 auto;
        padding: 0 var(--ds-spacing-6) var(--ds-spacing-5);
    }

    .btn-gray {
        border: 1px solid var(--color-gray-400);
        width: 100%;
        background-color: var(--color-gray-50);
        border-radius: 0.5rem;
        cursor: pointer;
        padding: 0.5rem;
        font-size: 0.875rem;

        &:hover {
            background-color: var(--color-gray-100);
            border-color: var(--color-gray-500);
        }
    }

    .context-block {
        display: inline-flex;
        background-color: #111112;
        border-radius: 5px;
        border: 1px solid #252527;
        padding: 14px 15px;
        width: max-content;
        margin-top: 0.5rem;
        align-items: center;
        flex-wrap: wrap;
        gap: 8px;

        img {
            width: 40px;
        }
        span {
            padding: 0;
        }
    }

    @media (max-width: 63.9375rem) {
        .conversation__thread,
        .conversation__composer {
            padding-inline: var(--ds-spacing-4);
            width: 85%;
        }

        .user-message {
            max-width: 100%;
        }
        .files-drawer {
            min-width: 0;
        }
        .llm-workspace {
            display: grid;
            grid-template-rows: auto minmax(0, 1fr);
        }
        :global(.llm-sidebar) {
            min-height: 0;
            flex-basis: auto;
        }
        .conversation {
            min-height: 0;
            overflow: hidden;
        }
        .conversation__header {
            display: none;
        }
        .files-drawer {
            inset-block-start: var(--ds-spacing-14);
        }
        :global(.desktop-sidebar-toggle) {
            display: none;
        }
    }

    @starting-style {
        .user-message--generated {
            opacity: 0;
            transform: translateY(var(--ds-spacing-2)) scale(0.98);
        }

        .activity-item--generated {
            opacity: 0;
            transform: translateY(var(--ds-spacing-2));
        }
    }

    @media (prefers-reduced-motion: reduce) {
        .response-actions :global(svg),
        .response-actions :global([aria-pressed='true'] svg) {
            transform: none;
            transition-duration: var(--ds-motion-duration-instant);
        }

        .thinking__dot {
            animation: none;
        }

        .message-toolbar,
        .user-message-row:hover .message-toolbar,
        .user-message-row:focus-within .message-toolbar,
        .assistant-message:hover .message-toolbar,
        .assistant-message:focus-within .message-toolbar {
            transform: none;
            transition-duration: var(--ds-motion-duration-instant);
        }

        .files-drawer,
        .files-drawer[data-open] {
            transition-duration: var(--ds-motion-duration-instant);
        }
    }

    @keyframes thinking-pulse {
        0%,
        100% {
            opacity: var(--ds-opacity-50);
            transform: scale(0.8);
        }
        50% {
            opacity: 1;
            transform: scale(1);
        }
    }
</style>
