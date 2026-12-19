"""Unit tests for monitor.mailer (offline, no network)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from monitor import mailer


class TestMailer(unittest.TestCase):
    def test_build_email_message_with_attachments(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            html_p = root / "report.html"
            brief_p = root / "brief.md"
            snap_p = root / "snapshot.json"

            html_p.write_text("<html><body>OK</body></html>", encoding="utf-8")
            brief_p.write_text("# 简报\n内容", encoding="utf-8")
            snap_p.write_text(
                json.dumps({"regime": "谨慎", "phase": "低位修复", "composite": -0.68}),
                encoding="utf-8",
            )

            msg = mailer.build_email_message(
                asof_date="2026-12-06",
                html_path=html_p,
                brief_path=brief_p,
                snapshot_path=snap_p,
                sender="sender@example.com",
                recipient="recipient@example.com",
            )
            self.assertIn("2026-12-06", msg["Subject"])
            self.assertIn("谨慎·低位修复", msg["Subject"])
            self.assertIn("-0.68", msg["Subject"])
            attachments = [p.get_filename() for p in msg.iter_attachments()]
            self.assertEqual(attachments, ["market_monitor_2026-12-06.html", "brief_2026-12-06.md"])


if __name__ == "__main__":
    unittest.main()
