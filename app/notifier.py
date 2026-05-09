import asyncio
import os
import smtplib
from email.message import EmailMessage

import httpx

from app.db import AsyncSessionLocal, IncidentRecord
from sqlalchemy import select, text


TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT = os.getenv("TELEGRAM_CHAT_ID", "")
SMTP_HOST = os.getenv("SMTP_HOST", "")
SMTP_PORT = int(os.getenv("SMTP_PORT", "587"))
SMTP_USER = os.getenv("SMTP_USER", "")
SMTP_PASS = os.getenv("SMTP_PASS", "")
EMAIL_FROM = os.getenv("EMAIL_FROM", "")


async def poll_incidents():
    last_id = 0
    while True:
        async with AsyncSessionLocal() as session:
            stmt = (
                select(IncidentRecord)
                .where(IncidentRecord.id > last_id)
                .order_by(IncidentRecord.id)
                .limit(10)
            )
            result = await session.execute(stmt)
            rows = result.scalars().all()
            for row in rows:
                if row.id > last_id:
                    last_id = row.id
                if row.severity in ("HIGH", "MEDIUM"):
                    msg = (
                        f"[{row.severity}] {row.class_name} "
                        f"on camera {row.camera_id} "
                        f"({row.confidence:.2f})"
                    )
                    await send_telegram(msg)
                    await send_email("CCTV Alert", msg)
        await asyncio.sleep(5)


async def send_telegram(text: str):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT:
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    async with httpx.AsyncClient() as client:
        await client.post(url, json={
            "chat_id": TELEGRAM_CHAT,
            "text": text,
        })


async def send_email(subject: str, body: str):
    if not SMTP_HOST or not EMAIL_FROM:
        return
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = EMAIL_FROM
    msg["To"] = EMAIL_FROM
    msg.set_content(body)
    loop = asyncio.get_running_loop()

    def _send():
        with smtplib.SMTP(SMTP_HOST, SMTP_PORT) as srv:
            if SMTP_USER and SMTP_PASS:
                srv.starttls()
                srv.login(SMTP_USER, SMTP_PASS)
            srv.send_message(msg)

    await loop.run_in_executor(None, _send)


if __name__ == "__main__":
    asyncio.run(poll_incidents())
