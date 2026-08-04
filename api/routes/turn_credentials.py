"""TURN credentials endpoint for time-limited WebRTC authentication.

FINMOZHI PATCH (2026-06-01): adds an optional Cloudflare Realtime TURN backend so
off-LAN browsers (and the in-Docker agent) relay through Cloudflare's public TURN
instead of the office coturn, which the office router won't expose to the internet.

Behaviour:
- If CF_TURN_KEY_ID and CF_TURN_API_TOKEN are set, generate_turn_credentials()
  fetches short-lived ICE servers from Cloudflare and returns them. Both the
  browser endpoint (/turn/credentials) and the server-side get_ice_servers()
  consume this same function, so one switch repoints everything.
- If those env vars are absent OR the Cloudflare call fails, it falls back to the
  original local-coturn HMAC behaviour (so LAN calls keep working untouched).

Cloudflare API:
  POST https://rtc.live.cloudflare.com/v1/turn/keys/$KEY_ID/credentials/generate-ice-servers
  Authorization: Bearer $API_TOKEN   body: {"ttl": <seconds>}

Original credential format (fallback):
- Username: {expiration_timestamp}:{user_id}
- Password: base64(hmac-sha1(shared_secret, username))
"""

import base64
import hashlib
import hmac
import json
import os
import time
import urllib.request
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException
from loguru import logger
from pydantic import BaseModel

from api.constants import (
    ENABLE_COTURN,
    ENVIRONMENT,
    TURN_CREDENTIAL_TTL,
    TURN_HOST,
    TURN_PORT,
    TURN_SECRET,
    TURN_TLS_PORT,
)
from api.db.models import UserModel
from api.enums import Environment
from api.services.auth.depends import get_user

router = APIRouter(prefix="/turn", tags=["turn"])

# ---- Static external TURN (finmozhi patch, e.g. ExpressTURN — no card) ---------
# EXT_TURN_URLS: comma-separated ICE urls, e.g.
#   "turn:relay1.expressturn.com:3478,turn:relay1.expressturn.com:443?transport=tcp,turns:relay1.expressturn.com:443?transport=tcp"
EXT_TURN_URLS = os.getenv("EXT_TURN_URLS")
EXT_TURN_USERNAME = os.getenv("EXT_TURN_USERNAME")
EXT_TURN_PASSWORD = os.getenv("EXT_TURN_PASSWORD")

# ---- Public reach for the LOCAL coturn (finmozhi patch, 2026-06-01) ------------
# After the office router was fixed to port-forward TURN (TCP 8443->coturn 3478,
# UDP relay 49152-49200, external-ip=203.101.41.220), off-LAN browsers can use the
# office coturn directly instead of ExpressTURN. The HMAC creds below work over any
# port, so we just append the public control URI to the coturn fallback URI list.
# On-LAN browsers + the in-Docker agent keep the LAN URIs (faster UDP path); off-LAN
# browsers use the public TCP-8443 URI (the only one that hairpins/forwards).
# TURN_PUBLIC_URIS: comma-separated, e.g. "turn:203.101.41.220:8443?transport=tcp"
TURN_PUBLIC_URIS = os.getenv("TURN_PUBLIC_URIS")


def _static_external_credentials(ttl: int) -> Optional[dict]:
    """Return static external TURN creds (ExpressTURN/Metered) if configured."""
    if not (EXT_TURN_URLS and EXT_TURN_USERNAME and EXT_TURN_PASSWORD):
        return None
    uris = [u.strip() for u in EXT_TURN_URLS.split(",") if u.strip()]
    if not uris:
        return None
    return {
        "username": EXT_TURN_USERNAME,
        "password": EXT_TURN_PASSWORD,
        "ttl": ttl,
        "uris": uris,
    }


# ---- Cloudflare Realtime TURN (finmozhi patch) --------------------------------
CF_TURN_KEY_ID = os.getenv("CF_TURN_KEY_ID")
CF_TURN_API_TOKEN = os.getenv("CF_TURN_API_TOKEN")
_CF_API = "https://rtc.live.cloudflare.com/v1/turn/keys/{key}/credentials/generate-ice-servers"

# Small cache so we don't hit the Cloudflare API on every connection. Holds the
# parsed {username, password, uris} and an absolute expiry timestamp.
_cf_cache = {"data": None, "exp": 0.0}


def _cloudflare_credentials(ttl: int) -> Optional[dict]:
    """Fetch short-lived ICE servers from Cloudflare. Returns dograh's
    {username, password, ttl, uris} dict, or None on any failure."""
    if not (CF_TURN_KEY_ID and CF_TURN_API_TOKEN):
        return None

    now = time.time()
    cached = _cf_cache["data"]
    if cached and _cf_cache["exp"] > now + 120:
        return cached

    try:
        req = urllib.request.Request(
            _CF_API.format(key=CF_TURN_KEY_ID),
            data=json.dumps({"ttl": ttl}).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {CF_TURN_API_TOKEN}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            payload = json.loads(resp.read().decode("utf-8"))

        # Find the iceServers entry that carries credentials (the TURN one).
        turn_entry = None
        for entry in payload.get("iceServers", []):
            if entry.get("username") and entry.get("credential"):
                turn_entry = entry
                break
        if not turn_entry:
            logger.error("Cloudflare TURN: no credentialed iceServers entry in response")
            return None

        urls = turn_entry["urls"]
        if isinstance(urls, str):
            urls = [urls]

        creds = {
            "username": turn_entry["username"],
            "password": turn_entry["credential"],
            "ttl": ttl,
            "uris": urls,
        }
        _cf_cache["data"] = creds
        _cf_cache["exp"] = now + ttl
        logger.info(
            f"Cloudflare TURN credentials issued ({len(urls)} URIs), ttl={ttl}s"
        )
        return creds
    except Exception as e:  # noqa: BLE001 — never let TURN setup hard-fail
        logger.error(f"Cloudflare TURN fetch failed, falling back to local coturn: {e}")
        return None


class TurnCredentialsResponse(BaseModel):
    """Response model for TURN credentials."""

    username: str
    password: str
    ttl: int
    uris: List[str]


class TurnConfigResponse(BaseModel):
    """Response model for TURN configuration status."""

    enabled: bool
    host: Optional[str] = None


def generate_turn_credentials(user_id: str, ttl: int = TURN_CREDENTIAL_TTL) -> dict:
    """Generate TURN credentials. Prefers Cloudflare (if configured), else the
    original local-coturn HMAC-SHA1 TURN-REST credentials.

    Args:
        user_id: Unique identifier for the user (for auditing)
        ttl: Time-to-live in seconds for the credentials

    Returns:
        Dictionary with username, password, ttl, and TURN URIs

    Raises:
        ValueError: If neither Cloudflare nor TURN_SECRET is configured
    """
    # 1) Static external TURN (ExpressTURN/Metered — off-LAN-capable, no card)
    ext = _static_external_credentials(ttl)
    if ext:
        return ext

    # 2) Cloudflare Realtime TURN (off-LAN-capable, public relay)
    cf = _cloudflare_credentials(ttl)
    if cf:
        return cf

    # 3) Fallback: original local-coturn HMAC behaviour (LAN path)
    if not TURN_SECRET:
        raise ValueError("TURN_SECRET is not configured")

    expiration = int(time.time()) + ttl
    username = f"{expiration}:{user_id}"
    password = base64.b64encode(
        hmac.new(
            TURN_SECRET.encode("utf-8"),
            username.encode("utf-8"),
            hashlib.sha1,
        ).digest()
    ).decode("utf-8")

    uris = []
    if ENVIRONMENT == Environment.LOCAL.value:
        uris.extend(
            [
                f"turn:{TURN_HOST}:{TURN_PORT}?transport=tcp",
                f"turn:{TURN_HOST}:{TURN_PORT}",
            ]
        )
    else:
        uris.extend(
            [
                f"turn:{TURN_HOST}:{TURN_PORT}",
                f"turn:{TURN_HOST}:{TURN_PORT}?transport=tcp",
            ]
        )
    if TURN_TLS_PORT:
        uris.extend(
            [
                f"turns:{TURN_HOST}:{TURN_TLS_PORT}",
                f"turns:{TURN_HOST}:{TURN_TLS_PORT}?transport=tcp",
            ]
        )

    # finmozhi patch: append the office coturn's public-reachable URI(s) so off-LAN
    # browsers relay through it (the LAN URIs above are unreachable off-LAN). Same
    # HMAC creds; ICE picks whichever URI is reachable per client network.
    if TURN_PUBLIC_URIS:
        uris.extend(
            u.strip() for u in TURN_PUBLIC_URIS.split(",") if u.strip()
        )

    return {
        "username": username,
        "password": password,
        "ttl": ttl,
        "uris": uris,
    }


@router.get("/credentials", response_model=TurnCredentialsResponse)
async def get_turn_credentials(
    user: UserModel = Depends(get_user),
) -> TurnCredentialsResponse:
    """Get time-limited TURN credentials for WebRTC connections (Cloudflare or local coturn).

    This endpoint generates ephemeral TURN credentials that are:
    - Valid for the configured TTL (default: 24 hours)
    - Cryptographically bound to the user via HMAC
    - Compatible with coturn's use-auth-secret mode

    Returns:
        TurnCredentialsResponse with username, password, ttl, and TURN URIs
    """
    if not ENABLE_COTURN:
        logger.warning("TURN credentials requested but ENABLE_COTURN is false")
        raise HTTPException(
            status_code=503,
            detail="TURN server not configured",
        )

    if not (CF_TURN_KEY_ID and CF_TURN_API_TOKEN) and not TURN_SECRET:
        logger.warning("TURN credentials requested but no TURN backend configured")
        raise HTTPException(
            status_code=503,
            detail="TURN server not configured",
        )

    try:
        credentials = generate_turn_credentials(str(user.id))
        logger.debug(f"Generated TURN credentials for user {user.id}")
        return TurnCredentialsResponse(**credentials)
    except Exception as e:
        logger.error(f"Failed to generate TURN credentials: {e}")
        raise HTTPException(
            status_code=500,
            detail="Failed to generate TURN credentials",
        )
