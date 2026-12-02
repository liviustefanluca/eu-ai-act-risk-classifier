"""Bearer-token principals for production. Only the sha256 of a token is stored.

Lookup is by hash in SQL. That leaks no timing signal an attacker can use: the hash of a guessed
token is uniformly random, so how far an index comparison gets says nothing about any real token.
The final hmac.compare_digest is belt and braces, not the security boundary.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import sqlite3
from collections.abc import Iterable

from .db import new_id, transaction
from .types import ActorKind, Principal, Role, Unauthorized


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def parse_roles(csv: str) -> frozenset[Role]:
    return frozenset(Role(r) for r in csv.split(",") if r)


def format_roles(roles: Iterable[Role]) -> str:
    return ",".join(sorted(r.value for r in roles))


class TokenAuth:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def principal_from_bearer(self, authorization_header: str | None) -> Principal:
        if not authorization_header:
            raise Unauthorized("missing bearer token")
        scheme, _, token = authorization_header.strip().partition(" ")
        token = token.strip()
        if scheme.lower() != "bearer" or not token:
            raise Unauthorized("expected 'Authorization: Bearer <token>'")
        digest = token_hash(token)
        with transaction(self._conn, write=False) as conn:
            row = conn.execute(
                "SELECT id, tenant_id, name, roles, kind, token_hash FROM app_user WHERE token_hash = ?",
                (digest,),
            ).fetchone()
        if row is None or not hmac.compare_digest(str(row["token_hash"]), digest):
            raise Unauthorized("invalid bearer token")
        return Principal(
            user_id=row["id"],
            tenant_id=row["tenant_id"],
            name=row["name"],
            roles=parse_roles(row["roles"]),
            kind=ActorKind(row["kind"]),
        )

    def add_user(
        self, tenant_id: str, name: str, roles: Iterable[Role], kind: ActorKind
    ) -> tuple[Principal, str]:
        """Create a user and return its token. The plaintext token is shown once and never stored."""
        role_set = frozenset(roles)
        token = secrets.token_urlsafe(32)
        user_id = new_id("usr")
        with transaction(self._conn) as conn:
            conn.execute(
                "INSERT INTO app_user (id, tenant_id, name, roles, kind, token_hash) VALUES (?,?,?,?,?,?)",
                (user_id, tenant_id, name, format_roles(role_set), kind.value, token_hash(token)),
            )
        principal = Principal(user_id=user_id, tenant_id=tenant_id, name=name, roles=role_set, kind=kind)
        return principal, token
