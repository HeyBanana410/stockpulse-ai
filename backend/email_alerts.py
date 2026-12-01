"""Recipient-locked Gmail alerts with process-local deduplication."""
import os
import smtplib
import ssl
from email.message import EmailMessage
from pathlib import Path
from threading import Lock

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)
SENT_KEYS: set[str] = set()
_SEND_LOCK = Lock()


def dispatch_locked_email(subject: str, body: str, dedup_key: str) -> dict:
    """Send only to DEMO_RECIPIENT_EMAIL; simulate if SMTP credentials are absent.

    Successfully sent and simulated keys are deduplicated in this process.
    Failed sends remain retryable. No caller-controlled recipient is accepted.
    """
    if not dedup_key.strip():
        raise ValueError("A nonempty deduplication key is required")
    with _SEND_LOCK:
        if dedup_key in SENT_KEYS:
            return {"status": "SKIPPED_DUPLICATE", "dedup_key": dedup_key}
        recipient = (os.getenv("DEMO_RECIPIENT_EMAIL") or "").strip()
        sender = (os.getenv("SMTP_SENDER_EMAIL") or "").strip()
        password = os.getenv("SMTP_APP_PASSWORD") or ""
        if not sender or not password:
            SENT_KEYS.add(dedup_key)
            return {"status": "SIMULATED_SENT", "recipient": recipient, "dedup_key": dedup_key}
        if not recipient or any(c in recipient for c in "\r\n,;") or "@" not in recipient:
            return {"status": "CONFIGURATION_ERROR", "error": "A single DEMO_RECIPIENT_EMAIL is required"}
        try:
            message = EmailMessage()
            message["Subject"], message["From"], message["To"] = subject, sender, recipient
            message.set_content(body)
            with smtplib.SMTP_SSL("smtp.gmail.com", 465, context=ssl.create_default_context(), timeout=20) as smtp:
                smtp.login(sender, password)
                refused = smtp.send_message(message, from_addr=sender, to_addrs=[recipient])
                if refused:
                    return {"status": "SEND_FAILED", "error": "SMTP recipient refused"}
        except (smtplib.SMTPException, OSError, ValueError):
            return {"status": "SEND_FAILED", "error": "SMTP delivery failed; credentials and connectivity should be checked"}
        SENT_KEYS.add(dedup_key)
        return {"status": "SENT", "recipient": recipient, "dedup_key": dedup_key}
