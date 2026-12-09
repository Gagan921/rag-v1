import datetime as dt
import hashlib
import hmac
import os
from dataclasses import dataclass

import jwt
from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchValue
from sqlalchemy import select

from app.db import SessionLocal, User

# Development default only. Set a long random JWT_SECRET in the environment for anything real.
JWT_SECRET = os.getenv("JWT_SECRET", "dev-only-secret-change-me")
JWT_HOURS = 12


def hash_password(password: str) -> str:
    salt = os.urandom(16)
    h = hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1, dklen=32)
    return f"scrypt${salt.hex()}${h.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        _, salt, h = stored.split("$")
        calc = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=2**14, r=8, p=1, dklen=32)
        return hmac.compare_digest(calc.hex(), h)
    except Exception:  # noqa: BLE001
        return False


def make_token(user) -> str:
    exp = dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=JWT_HOURS)
    return jwt.encode({"sub": user.id, "tid": user.tenant_id, "exp": exp}, JWT_SECRET, algorithm="HS256")


def decode_token(token: str) -> dict:
    return jwt.decode(token, JWT_SECRET, algorithms=["HS256"])


@dataclass(frozen=True)
class Scope:
    """Who is asking. Built server-side from the database, never from request input."""
    tenant_id: str
    user_id: str

    @property
    def principals(self):
        return [f"u:{self.user_id}", f"t:{self.tenant_id}"]


def qdrant_filter(scope) -> Filter:
    """The mandatory access filter. Every vector search and scroll must use it."""
    if not isinstance(scope, Scope) or not scope.tenant_id or not scope.user_id:
        raise PermissionError("A valid scope is required for every search")
    return Filter(must=[
        FieldCondition(key="tenant_id", match=MatchValue(value=scope.tenant_id)),
        FieldCondition(key="acl_principals", match=MatchAny(any=scope.principals)),
    ])


def scope_for_email(email: str) -> Scope:
    """For scripts and evals: build a scope for an existing user."""
    with SessionLocal() as s:
        user = s.scalars(select(User).where(User.email == (email or "").strip().lower())).first()
    if not user:
        raise SystemExit(f"User not found: {email!r}. Set EVAL_EMAIL to the email of an existing user.")
    return Scope(tenant_id=user.tenant_id, user_id=user.id)
