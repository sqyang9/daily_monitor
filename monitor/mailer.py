"""SMTP email delivery for latest HTML report + 1-page Markdown brief."""

from __future__ import annotations

import argparse
import json
import os
import smtplib
import ssl
from email.message import EmailMessage
from pathlib import Path
from typing import Dict, Optional

from . import config

DEFAULT_RECIPIENT = ""
ENV_EMAIL_PATH = config.PROJECT_ROOT / ".env.email"


def load_email_env(env_path: Path = ENV_EMAIL_PATH) -> Dict[str, str]:
    """Load key=value pairs from .env.email, letting explicit os.environ override."""
    cfg: Dict[str, str] = {}
    if env_path.exists():
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k:
                cfg[k] = v
    for key in ("SMTP_HOST", "SMTP_PORT", "SMTP_USER", "SMTP_PASS", "EMAIL_FROM", "EMAIL_TO"):
        if os.environ.get(key):
            cfg[key] = os.environ[key].strip()
    cfg.setdefault("SMTP_HOST", "smtp.126.com")
    cfg.setdefault("SMTP_PORT", "465")
    cfg.setdefault("EMAIL_TO", DEFAULT_RECIPIENT)
    return cfg


def build_email_message(
    *,
    asof_date: str,
    html_path: Path,
    brief_path: Path,
    snapshot_path: Optional[Path] = None,
    sender: str,
    recipient: str,
) -> EmailMessage:
    """Construct multipart EmailMessage with brief body + HTML & MD attachments."""
    brief_text = brief_path.read_text(encoding="utf-8") if brief_path.exists() else "（简报文件缺失）"

    subject = f"[市场状态] {asof_date} 每日客观监控报告"
    if snapshot_path and snapshot_path.exists():
        try:
            snap = json.loads(snapshot_path.read_text(encoding="utf-8"))
            regime = snap.get("regime", "")
            phase = snap.get("phase")
            comp = snap.get("composite")
            phase_str = f"·{phase}" if phase else ""
            comp_str = f"（综合 {float(comp):+.2f}）" if isinstance(comp, (int, float)) else ""
            subject = f"[市场状态] {asof_date} {regime}{phase_str}{comp_str}"
        except Exception:
            pass

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = recipient
    msg.set_content(brief_text, subtype="plain", charset="utf-8")

    if html_path.exists():
        msg.add_attachment(
            html_path.read_bytes(),
            maintype="text",
            subtype="html",
            filename=f"market_monitor_{asof_date}.html",
        )
    if brief_path.exists():
        msg.add_attachment(
            brief_path.read_bytes(),
            maintype="text",
            subtype="markdown",
            filename=f"brief_{asof_date}.md",
        )
    return msg


def send_report(
    *,
    asof_date: str,
    html_path: Path,
    brief_path: Path,
    snapshot_path: Optional[Path] = None,
    env_path: Path = ENV_EMAIL_PATH,
    dry_run: bool = False,
) -> bool:
    """Send latest HTML and brief MD via SMTP SSL (465) or STARTTLS (587)."""
    cfg = load_email_env(env_path)
    host = cfg.get("SMTP_HOST", "smtp.126.com")
    port = int(cfg.get("SMTP_PORT", "465"))
    user = cfg.get("SMTP_USER", "").strip()
    password = cfg.get("SMTP_PASS", "").strip()
    sender = cfg.get("EMAIL_FROM", "").strip() or user
    recipient = cfg.get("EMAIL_TO", DEFAULT_RECIPIENT).strip() or DEFAULT_RECIPIENT

    if not dry_run and (not user or not password or password.startswith("YOUR_") or not recipient):
        print(
            f"[邮件跳过] 未配置完整的 SMTP 凭证或收件人。请填写 {env_path} 中的 SMTP_USER、SMTP_PASS 与 EMAIL_TO，"
            "然后运行 `python3 -m monitor.mailer --test` 测试发送。"
        )
        return False

    msg = build_email_message(
        asof_date=asof_date,
        html_path=html_path,
        brief_path=brief_path,
        snapshot_path=snapshot_path,
        sender=sender or "dryrun@localhost",
        recipient=recipient or "recipient@example.com",
    )

    if dry_run:
        attachments = [p.get_filename() for p in msg.iter_attachments()]
        print(f"[邮件演练] To={recipient} | Subject={msg['Subject']} | Attachments={attachments}")
        return True

    context = ssl.create_default_context()
    if port == 465:
        with smtplib.SMTP_SSL(host, port, timeout=30, context=context) as server:
            server.login(user, password)
            server.send_message(msg)
    else:
        with smtplib.SMTP(host, port, timeout=30) as server:
            server.ehlo()
            server.starttls(context=context)
            server.ehlo()
            server.login(user, password)
            server.send_message(msg)

    print(f"[邮件已发送] {msg['Subject']} -> {recipient}")
    return True


def _find_latest_report_files(reports_dir: Path = config.REPORTS_DIR) -> tuple[str, Path, Path, Optional[Path]]:
    day_dirs = sorted(reports_dir.glob("20??-??-??"), reverse=True)
    if day_dirs:
        d = day_dirs[0]
        return d.name, d / "report.html", d / "brief.md", d / "snapshot.json"
    return "latest", reports_dir / "latest.html", reports_dir / "latest_brief.md", None


def main() -> int:
    parser = argparse.ArgumentParser(description="发送最新市场状态 HTML 与简报 MD 邮件")
    parser.add_argument("--test", action="store_true", help="立即发送最新一期报告以验证 SMTP 配置")
    parser.add_argument("--dry-run", action="store_true", help="只组装邮件不实际发送")
    args = parser.parse_args()

    asof, html_p, brief_p, snap_p = _find_latest_report_files()
    ok = send_report(
        asof_date=asof,
        html_path=html_p,
        brief_path=brief_p,
        snapshot_path=snap_p,
        dry_run=args.dry_run,
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
