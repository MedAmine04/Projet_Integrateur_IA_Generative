"""Adaptateur Telegram (python-telegram-bot ≥ 21) relié à l'API MaintiDoc.

  TELEGRAM_BOT_TOKEN=... MAINTIDOC_API_URL=http://api:8000 MAINTIDOC_SERVICE_KEY=... python -m maintidoc.bot.telegram_bot

Sécurité : conversations privées uniquement (un groupe exposerait historiques et tickets à d'autres personnes) ;
taille des photos contrôlée avant téléchargement ; le contenu des messages et le jeton ne sont jamais journalisés ;
les boutons ✅/❌ renvoient une commande que l'API revérifie (utilisateur + empreinte du brouillon).
"""
from __future__ import annotations

import asyncio
import logging
import os

import httpx
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.constants import ChatAction
from telegram.ext import Application, CallbackQueryHandler, ContextTypes, MessageHandler, filters

from ..config import load_env
from .logic import ApiClient, BotLogic, Reply, split_message

log = logging.getLogger("maintidoc.bot")
MAX_PHOTO_BYTES = 8 * 1024 * 1024


def _markup(reply: Reply) -> InlineKeyboardMarkup | None:
    if not reply.buttons:
        return None
    return InlineKeyboardMarkup([[InlineKeyboardButton(label, callback_data=cmd[:64])] for label, cmd in reply.buttons])


async def _send(message, replies: list[Reply]) -> None:
    for reply in replies:
        chunks = split_message(reply.text)
        for i, chunk in enumerate(chunks):
            await message.reply_text(chunk, reply_markup=_markup(reply) if i == len(chunks) - 1 else None)


def build_application(token: str, logic: BotLogic, base_url: str | None = None) -> Application:
    """`base_url` sert uniquement aux vérifications locales (faux serveur Telegram)."""

    async def run(chat, user_id: str, text: str, photo: bytes | None) -> list[Reply]:
        await chat.send_action(ChatAction.TYPING)
        return await asyncio.to_thread(logic.handle, user_id, text, photo)     # appels HTTP synchrones hors boucle

    async def on_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        msg, user, chat = update.effective_message, update.effective_user, update.effective_chat
        if msg is None or user is None or chat is None:
            return
        if chat.type != "private":
            await msg.reply_text("MaintiDoc fonctionne uniquement en conversation privée.")
            return
        photo = None
        if msg.photo:
            best = msg.photo[-1]
            if best.file_size and best.file_size > MAX_PHOTO_BYTES:
                await msg.reply_text("⛔ Photo trop volumineuse (8 Mo maximum).")
                return
            photo = bytes(await (await best.get_file()).download_as_bytearray())
            if len(photo) > MAX_PHOTO_BYTES:
                await msg.reply_text("⛔ Photo trop volumineuse (8 Mo maximum).")
                return
        await _send(msg, await run(chat, str(user.id), msg.text or msg.caption or "", photo))

    async def on_button(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        q, user, chat = update.callback_query, update.effective_user, update.effective_chat
        if q is None or user is None or chat is None or q.message is None or chat.type != "private":
            return
        await q.answer()
        if (q.data or "").startswith("/approve") or q.data == "/cancel":
            try:
                await q.edit_message_reply_markup(reply_markup=None)       # un brouillon = une seule décision
            except Exception:
                pass
        await _send(q.message, await run(chat, str(user.id), q.data or "", None))

    builder = Application.builder().token(token)
    if base_url:
        builder = builder.base_url(f"{base_url}/bot").base_file_url(f"{base_url}/file/bot")
    app = builder.build()
    app.add_handler(MessageHandler((filters.TEXT | filters.PHOTO | filters.COMMAND) & ~filters.UpdateType.EDITED, on_message))
    app.add_handler(CallbackQueryHandler(on_button))
    return app


def main() -> None:    # nécessite un vrai jeton Telegram
    load_env()         # lit .env (sans écraser les variables déjà définies)
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)       # les URL de l'API Telegram contiennent le jeton
    token, key = os.environ.get("TELEGRAM_BOT_TOKEN", ""), os.environ.get("MAINTIDOC_SERVICE_KEY", "")
    if not token or len(key) < 16:
        raise SystemExit("TELEGRAM_BOT_TOKEN et MAINTIDOC_SERVICE_KEY (16 caractères minimum) sont obligatoires.")
    http = httpx.Client(base_url=os.environ.get("MAINTIDOC_API_URL", "http://localhost:8000"), timeout=240)
    build_application(token, BotLogic(ApiClient(http, key, "telegram"))).run_polling(allowed_updates=["message", "callback_query"])


if __name__ == "__main__":
    main()