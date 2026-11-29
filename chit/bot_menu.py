"""Telegram bot command menu: the slash commands Chit actually handles."""

from __future__ import annotations

import logging
from typing import Any

log = logging.getLogger(__name__)

# Shown to everyone (the chat menu button uses this default list).
DEFAULT_COMMANDS = [
    {"command": "help", "description": "How Chit works and what it can do"},
    {"command": "status", "description": "How Chit is doing right now"},
    {"command": "repos", "description": "Repos cloned onto the Sprite"},
    {"command": "diff", "description": "Open your latest code diff"},
    {"command": "remember", "description": "Save a note about you for later"},
    {"command": "recall", "description": "Find your saved notes by meaning"},
    {"command": "reset", "description": "Clear the conversation (keeps project notes)"},
]

# Extra commands the owner can use; set with a chat-specific scope.
OWNER_EXTRA_COMMANDS = [
    {"command": "read", "description": "Fetch a link and summarize it"},
    {"command": "model", "description": "Choose the chat model"},
    {"command": "stickers", "description": "Turn reply stickers on or off"},
]

OWNER_COMMANDS = DEFAULT_COMMANDS + OWNER_EXTRA_COMMANDS


def register_bot_menu(messenger: Any, owner_chat_id: int | None = None) -> None:
    """Publish the command list and use the default commands menu button."""
    set_cmds = getattr(messenger, "set_my_commands", None)
    set_btn = getattr(messenger, "set_chat_menu_button", None)
    if not callable(set_cmds):
        return
    set_cmds(DEFAULT_COMMANDS)
    if owner_chat_id:
        set_cmds(OWNER_COMMANDS, scope={"type": "chat", "chat_id": int(owner_chat_id)})
    if callable(set_btn):
        set_btn({"type": "commands"})
    log.info("registered Telegram command menu (%d default, %d owner)",
             len(DEFAULT_COMMANDS), len(OWNER_COMMANDS))
