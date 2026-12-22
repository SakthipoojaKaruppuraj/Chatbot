
from sqlalchemy import select
from sqlalchemy.orm import Session

from history.database.models import User


class UserRepository:

    @staticmethod
    def get_by_email(db: Session, email: str):
        return db.scalar(
            select(User).where(User.email == email.lower().strip())
        )

    @staticmethod
    def create_user(
        db: Session,
        email: str,
        password_hash: str,
    ):
        user = User(
            email=email.lower().strip(),
            password_hash=password_hash,
        )

        db.add(user)
        db.flush()

        return user
