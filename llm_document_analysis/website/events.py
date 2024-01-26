# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module extending backend with ASGI (Asynchronous Server Gateway Interface)
handler to allow event-based websocket communication.
"""


import socketio

sio = socketio.AsyncServer(async_mode="asgi", cors_allowed_origins="*")
