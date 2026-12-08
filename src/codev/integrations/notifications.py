"""Slack and Microsoft Teams webhook notifications for PR delivery and blocked runs."""

from __future__ import annotations

import os

import httpx

from codev.config.schema import NotificationsConfig
from codev.security.citadel import Citadel


class Notifier:
    """Sends redacted status notifications to Slack or Microsoft Teams webhooks when configured."""

    def __init__(
        self,
        config: NotificationsConfig | None = None,
        citadel: Citadel | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.config = config or NotificationsConfig()
        self.citadel = citadel or Citadel()
        self._external_client = http_client

    def notify(self, title: str, message: str) -> dict[str, bool]:
        safe_title = self.citadel.redact_text(title)
        safe_msg = self.citadel.redact_text(message)
        results: dict[str, bool] = {}

        slack_url = os.environ.get(self.config.slack_webhook_env, "").strip()
        if slack_url:
            results["slack"] = self._post_json(
                slack_url,
                {"text": f"*{safe_title}*\n{safe_msg}"},
            )

        teams_url = os.environ.get(self.config.teams_webhook_env, "").strip()
        if teams_url:
            results["teams"] = self._post_json(
                teams_url,
                {"title": safe_title, "text": safe_msg},
            )

        return results

    def _post_json(self, url: str, payload: dict[str, str]) -> bool:
        client = self._external_client or httpx.Client(timeout=10.0)
        try:
            resp = client.post(url, json=payload)
            return resp.status_code < 400
        except httpx.HTTPError:
            return False
        finally:
            if self._external_client is None:
                client.close()
