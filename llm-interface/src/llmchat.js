import { get, writable } from 'svelte/store';

/**
 * @typedef {{ type: string, message: string, response: string, prompt: string, context: any[], paragraphs: any }} HistoryEntryMessage
 * @typedef {{ id: string, continued?: boolean }} Chat
 */

const CHAT_HIST_CACHE_KEY = 'cache-history';
const CHAT_CTXT_CACHE_KEY = 'cache-ctxt';
const CHAT_LIST_CACHE_KEY = 'cache-list';
const CHAT_FILE_CACHE_KEY = 'cache-files';

export class Session {
    /**
     * @param {{ id: string, apiRootUrl: string }} opts
     */
    constructor({ id, apiRootUrl }) {
        this.id = id;
        this.apiRootUrl = apiRootUrl;
    }

    /** @returns {Promise<Chat>} */
    async requestNewChat() {
        console.log('[Session][requestNewChat] requesting new chat ...');
        return await fetch(this.apiRootUrl + '/session/new_chat')
            .then((r) => r.json())
            .then((chat) => {
                console.log('[Session][requestNewChat] ... new chat received.', chat);
                return chat;
            })
            .catch((e) => {
                console.error('[Session][requestNewChat] ... failed to request new chat.');
                console.error(e);
            });
    }

    /**  @returns {Promise<Session>} Created session. */
    static async requestNewSession(apiRootUrl, username) {
        console.log(`[Session][requestNewSession] creating a new session ...`);
        return fetch(apiRootUrl + '/new_session', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ id: username })
        })
            .then((r) => r.json())
            .then(({ id }) => {
                const sessOpts = { id, apiRootUrl };
                console.log(`[Session][requestNewSession] ... new session received`, id);
                return new Session(sessOpts);
            })
            .catch((e) => {
                console.log(`[Session][requestNewSession] failed to create a new session`);
                console.error(e);
            });
    }
}

export class LLMApi {
    constructor({ apiRootUrl, username, session, chat }) {
        /** @type {string} */
        this.apiRootUrl = apiRootUrl;
        /** @type {string} */
        this.user = username;
        /** @type {Session} */
        this.session = session;
        /** @type {Chat} */
        this.chat = chat;
    }

    async getUserChatList() {
        return fetch(this.apiRootUrl + '/session/get_chat_list', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ id: this.user })
        })
            .then((r) => r.json())
            .then((r) => r.data);
    }

    async getChatContent(chatId) {
        return fetch(this.apiRootUrl + '/session/get_chat_content', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ id: chatId })
        }).then((r) => r.json());
    }

    /**
     * @param {string} prompt
     * @returns {Promise<HistoryEntryMessage>}
     */
    async immediateResponse(prompt) {
        return fetch(this.apiRootUrl + '/session/prompt', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ prompt, chat_id: this.chat.id })
        });
    }

    async streamedResponse(prompt) {
        return fetch(this.apiRootUrl + '/session/streaming', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ prompt, chat_id: this.chat.id })
        });
    }

    async newChat() {
        this.chat = await this.session.requestNewChat();
        return this.chat;
    }

    async addDeviceToContext(deviceId) {
        console.log(`[LLMApi][addDeviceToContext] adding ${deviceId} to context`);
        return fetch(this.apiRootUrl + '/session/add_component', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ prompt: deviceId, chat_id: this.chat.id })
        }).then((r) => r.json());
    }

    async removeDeviceFromContext(deviceId) {
        console.log(`[LLMApi][removeDeviceFromContext] removing ${deviceId} from context`);

        return fetch(this.apiRootUrl + '/session/remove_component', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ prompt: deviceId, chat_id: this.chat.id })
        }).then((r) => r.json());
    }

    async getDeviceList() {
        return await fetch(this.apiRootUrl + '/components').then((r) => r.json());
    }

    async getModelList() {
        return await fetch(this.apiRootUrl + '/models').then((r) => r.json());
    }

    async switchModel(model) {
        return fetch(this.apiRootUrl + '/session/switch_model', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ prompt: model, chat_id: this.chat.id })
        }).then((r) => r.json());
    }

    async uploadFiles(newFiles) {
        console.log(`[LLMApi][uploadFiles] uploading files`);

        const fileData = new FormData();
        newFiles.forEach((file) => {
            fileData.append('files', file);
            fileData.append('tags', '');
            fileData.append('file_types', this.getFileType(file.name));
        });
        fileData.set('chat_id', this.chat.id);

        return fetch(this.apiRootUrl + '/session/add_user_docs', {
            method: 'POST',
            body: fileData
        }).then((r) => r.json());
    }

    async removeFile(fileId) {
        return fetch(this.apiRootUrl + '/session/remove_chat_docs', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ chat_id: this.chat.id, document_ids: [fileId] })
        }).then((r) => r.json());
    }

    async getSupportedFileTypes() {
        this.filetypes = await fetch(this.apiRootUrl + '/type_options').then((r) => r.json());
    }

    getFileType(filename) {
        const extension = filename.split('.').length > 1 ? filename.split('.').pop() : '';
        return this.filetypes?.file_extension_mapping?.[extension]?.[0] ?? 'auto';
    }

    /**
     * @param {boolean} feedback
     */
    async feedback(feedback) {
        return fetch(this.apiRootUrl + '/session/feedback', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ feedback, id: this.chat.id })
        }).then((r) => r.json());
    }

    async removeChat(chatId) {
        return fetch(this.apiRootUrl + '/session/remove_chat', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ id: chatId })
        });
    }
}

const updateLocalStorage = () => {
    if (typeof window !== 'undefined') {
        let chatHistoryValue = get(chatHistory);
        if (chatHistoryValue) window.localStorage.setItem(CHAT_HIST_CACHE_KEY, JSON.stringify(chatHistoryValue));

        let chatContextValue = get(chatContext);
        if (chatContextValue) window.localStorage.setItem(CHAT_CTXT_CACHE_KEY, JSON.stringify(chatContextValue));
    }
};

const loadChatHistory = () => {
    console.log('[loadChatHistory] loading chat history ...');
    let cachedChatContext = [];
    let cachedChatHistory = [];
    let cachedChatList = [];
    let cachedChatFiles = [];

    if (typeof window !== 'undefined' && window.localStorage.getItem(CHAT_HIST_CACHE_KEY)) {
        try {
            cachedChatHistory = JSON.parse(window.localStorage.getItem(CHAT_HIST_CACHE_KEY));
            cachedChatContext = JSON.parse(window.localStorage.getItem(CHAT_CTXT_CACHE_KEY));
            cachedChatList = JSON.parse(window.localStorage.getItem(CHAT_LIST_CACHE_KEY));
            cachedChatFiles = JSON.parse(window.localStorage.getItem(CHAT_FILE_CACHE_KEY));
            console.log('[loadChatHistory] ... loaded', cachedChatContext, cachedChatHistory);
        } catch (e) {
            console.log(e);
        }
    }

    return { cachedChatContext, cachedChatHistory, cachedChatList, cachedChatFiles };
};

export const chatContext = writable(loadChatHistory().cachedChatContext);
export const chatHistory = writable(loadChatHistory().cachedChatHistory);
export const chatList = writable(loadChatHistory().cachedChatList);
export const chatFiles = writable(loadChatHistory().cachedChatFiles);

chatHistory.subscribe(updateLocalStorage);
chatContext.subscribe(updateLocalStorage);
chatList.subscribe(updateLocalStorage);
chatFiles.subscribe(updateLocalStorage);
