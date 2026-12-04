"""Users, password hashing and JWT access tokens (docs/DECISIONS.md D39).

Roles: `engineer` (diagnose, browse) and `reviewer` (everything an engineer can do, plus approve,
edit or reject reports). Passwords are hashed with scrypt (stdlib); tokens are HS256 JWTs signed with
ROOTLINE_JWT_SECRET, which is read from the environment only.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
import secrets
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

import jwt
from sqlalchemy import select

from rootline.db.models import UserRow

Role = Literal["engineer", "reviewer"]
ROLES: tuple[Role, ...] = ("engineer", "reviewer")
TOKEN_TTL = timedelta(hours=8)
ALGORITHM = "HS256"
_SCRYPT = {"n": 2**14, "r": 8, "p": 1}


class AuthError(PermissionError):
    pass


def jwt_secret() -> str:
    secret = os.getenv("ROOTLINE_JWT_SECRET", "")
    if len(secret) < 32:
        raise RuntimeError("ROOTLINE_JWT_SECRET must be set to at least 32 characters (see .env.example)")
    return secret


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, **_SCRYPT)
    return "scrypt$" + base64.b64encode(salt).decode() + "$" + base64.b64encode(digest).decode()


def check_password(password: str, stored: str) -> bool:
    try:
        scheme, salt_b64, digest_b64 = stored.split("$")
    except ValueError:
        return False
    if scheme != "scrypt":
        return False
    digest = hashlib.scrypt(password.encode(), salt=base64.b64decode(salt_b64), **_SCRYPT)
    return hmac.compare_digest(digest, base64.b64decode(digest_b64))


def create_user(store: Any, username: str, role: str, password: str, replace: bool = False) -> None:
    if role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}")
    if len(password) < 8:
        raise ValueError("password must have at least 8 characters")
    with store.Session.begin() as s:
        row = s.get(UserRow, username)
        if row is not None and not replace:
            raise ValueError(f"user {username!r} exists")
        if row is None:
            s.add(UserRow(username=username, role=role, password_hash=hash_password(password)))
        else:
            row.role, row.password_hash = role, hash_password(password)
        store._audit(s, "system", "user_upsert", "user", username, "auth", role=role)


def authenticate(store: Any, username: str, password: str) -> UserRow:
    with store.Session() as s:
        row = s.scalars(select(UserRow).where(UserRow.username == username)).first()
    # compare against a dummy hash for unknown users so timing does not reveal which names exist
    if not check_password(password, row.password_hash if row else _DUMMY) or row is None:
        raise AuthError("invalid username or password")
    return row


def get_user(store: Any, username: str) -> UserRow | None:
    with store.Session() as s:
        return s.get(UserRow, username)


def credential_version(password_hash: str) -> str:
    """Short fingerprint of the stored hash (salted, so it changes with every password set): a token
    carries it and stops working when the password is changed or reset."""
    return hashlib.sha256(password_hash.encode()).hexdigest()[:16]


def issue_token(username: str, role: str, password_hash: str, ttl: timedelta = TOKEN_TTL) -> str:
    now = datetime.now(UTC)
    return jwt.encode({"sub": username, "role": role, "pwv": credential_version(password_hash), "iat": now,
                       "exp": now + ttl}, jwt_secret(), algorithm=ALGORITHM)


def token_still_valid(claims: dict[str, Any], user: Any) -> bool:
    """A deleted user, a changed role or a changed password invalidates earlier tokens."""
    return (user is not None and user.role == claims["role"]
            and hmac.compare_digest(str(claims.get("pwv", "")), credential_version(user.password_hash)))


def decode_token(token: str) -> dict[str, Any]:
    try:
        claims = jwt.decode(token, jwt_secret(), algorithms=[ALGORITHM],
                            options={"require": ["sub", "role", "pwv", "exp"]})
    except jwt.PyJWTError as exc:
        raise AuthError(f"invalid token ({type(exc).__name__})") from exc
    if claims.get("role") not in ROLES:
        raise AuthError("invalid role")
    return claims


_DUMMY = hash_password(secrets.token_urlsafe(16))


def main(argv: list[str] | None = None) -> None:
    """`python -m rootline.auth create-user NAME ROLE` (password from ROOTLINE_NEW_PASSWORD or a prompt)."""
    import argparse
    import getpass

    from rootline.config import db_url
    from rootline.db.store import Store

    ap = argparse.ArgumentParser(description=main.__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    cu = sub.add_parser("create-user")
    cu.add_argument("username")
    cu.add_argument("role", choices=ROLES)
    cu.add_argument("--replace", action="store_true")
    args = ap.parse_args(argv)
    password = os.getenv("ROOTLINE_NEW_PASSWORD") or getpass.getpass("password: ")
    create_user(Store(db_url()), args.username, args.role, password, replace=args.replace)
    print(f"user {args.username!r} ({args.role})")


if __name__ == "__main__":
    main()
