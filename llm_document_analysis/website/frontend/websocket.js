/*
 * Copyright (c) 2026 Antmicro <www.antmicro.com>
 *
 * SPDX-License-Identifier: Apache-2.0
 */


import { io } from 'https://cdn.socket.io/4.8.0/socket.io.esm.min.js';


const session = await Session.instance();
const websocket = io(`${window.location.protocol === "https:" ? "wss" : "ws"}://${window.location.host}/`, {auth: {
    session_id: session.id
}} );

websocket.on('connect', () => {
    console.log('Connected to the server.');
    setStatusByCode(1001);
});

websocket.on('disconnect', () => {
    console.log('Disconnected from the server.');
    setStatusText("Disconnected", "status-disconnected");
});

websocket.on('update_status', (code) => {
    const numericCode = parseInt(code);
    setStatusByCode(numericCode);
    console.log(`Received the status update: ${numericCode}`)
});