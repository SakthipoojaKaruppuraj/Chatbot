
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

from backend.config import logger
from history.database.connection import SessionLocal
from history.database.models import RefreshToken
from history.repositories.user_repository import UserRepository

from backend.auth.security import (
    hash_password,
    verify_password,
    create_access_token,
    create_refresh_token,
    hash_refresh_token,
    get_refresh_token_expiry,
)


class AuthService:

    @staticmethod
    def _issue_refresh_token(db, user_id: int) -> str:
        raw_token = create_refresh_token()

        db.add(
            RefreshToken(
                user_id=user_id,
                token_hash=hash_refresh_token(raw_token),
                expires_at=get_refresh_token_expiry(),
            )
        )

        return raw_token

    @staticmethod
    def register(email: str, password: str):
        normalized_email = email.lower().strip()

        try:
            with SessionLocal.begin() as db:
                existing_user = UserRepository.get_by_email(
                    db, normalized_email
                )

                if existing_user:
                    raise ValueError("Email is already registered.")

                user = UserRepository.create_user(
                    db,
                    normalized_email,
                    hash_password(password),
                )

                user_id = user.id
                user_email = user.email

                refresh_token = AuthService._issue_refresh_token(
                    db, user_id
                )

            return {
                "user_id": user_id,
                "email": user_email,
                "access_token": create_access_token(user_id),
                "refresh_token": refresh_token,
                "token_type": "bearer",
            }

        except IntegrityError:
            raise ValueError("Email is already registered.")
        except SQLAlchemyError as error:
            logger.error(
                "Database auth operation failed | operation=register | error=%s",
                type(error).__name__,
            )
            raise

    @staticmethod
    def login(email: str, password: str):
        try:
            with SessionLocal.begin() as db:
                user = UserRepository.get_by_email(
                    db, email.lower().strip()
                )

                if not user or not verify_password(
                    password, user.password_hash
                ):
                    raise ValueError("Invalid email or password.")

                user_id = user.id
                user_email = user.email

                refresh_token = AuthService._issue_refresh_token(
                    db, user_id
                )

            return {
                "user_id": user_id,
                "email": user_email,
                "access_token": create_access_token(user_id),
                "refresh_token": refresh_token,
                "token_type": "bearer",
            }
        except SQLAlchemyError as error:
            logger.error(
                "Database auth operation failed | operation=login | error=%s",
                type(error).__name__,
            )
            raise

    @staticmethod
    def refresh(raw_token: str):
        token_hash = hash_refresh_token(raw_token)
        now = datetime.now(timezone.utc)
        replay_detected = False

        try:
            with SessionLocal.begin() as db:
                stored_token = db.scalar(
                    select(RefreshToken)
                    .where(RefreshToken.token_hash == token_hash)
                    .with_for_update()
                )

                if stored_token is None or stored_token.expires_at <= now:
                    raise ValueError("Invalid or expired refresh token.")

                if stored_token.revoked_at is not None:
                    # Replay of a rotated token compromises the session family;
                    # revoke all active refresh tokens for this user and commit.
                    active_tokens = db.scalars(
                        select(RefreshToken)
                        .where(
                            RefreshToken.user_id == stored_token.user_id,
                            RefreshToken.revoked_at.is_(None),
                        )
                        .with_for_update()
                    ).all()
                    for active_token in active_tokens:
                        active_token.revoked_at = now
                    replay_detected = True
                    logger.warning(
                        "Refresh token replay detected | revoked_active=%d",
                        len(active_tokens),
                    )
                else:
                    user_id = stored_token.user_id

                    from history.database.models import User

                    user = db.get(User, user_id)

                    if user is None:
                        raise ValueError("User not found.")

                    user_email = user.email

                    # Revoke the old token before issuing its replacement.
                    stored_token.revoked_at = now

                    new_refresh_token = AuthService._issue_refresh_token(
                        db, user_id
                    )
        except SQLAlchemyError as error:
            logger.error(
                "Database auth operation failed | operation=refresh | error=%s",
                type(error).__name__,
            )
            raise

        if replay_detected:
            raise ValueError("Invalid or expired refresh token.")

        return {
            "user_id": user_id,
            "email": user_email,
            "access_token": create_access_token(user_id),
            "refresh_token": new_refresh_token,
            "token_type": "bearer",
        }

    @staticmethod
    def revoke_refresh_token(raw_token: str | None):
        if not raw_token:
            return

        token_hash = hash_refresh_token(raw_token)
        now = datetime.now(timezone.utc)

        try:
            with SessionLocal.begin() as db:
                stored_token = db.scalar(
                    select(RefreshToken)
                    .where(RefreshToken.token_hash == token_hash)
                    .with_for_update()
                )

                if stored_token and stored_token.revoked_at is None:
                    stored_token.revoked_at = now
        except SQLAlchemyError as error:
            logger.error(
                "Database auth operation failed | operation=revoke_refresh_token | error=%s",
                type(error).__name__,
            )
            raise
