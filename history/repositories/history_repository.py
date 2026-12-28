
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from history.database.models import Conversation, Message


class HistoryRepository:

    @staticmethod
    def get_conversation(
        db: Session,
        session_id: str,
        user_id: int | None = None,
    ):
        query = select(Conversation).where(
            Conversation.session_id == session_id
        )

        if user_id is not None:
            query = query.where(Conversation.user_id == user_id)

        return db.scalar(query)

    @staticmethod
    def get_or_create_conversation(
        db: Session,
        session_id: str,
        user_id: int,
        owner_id: str | None = None,
    ):
        conversation = db.scalar(
            select(Conversation)
            .where(Conversation.session_id == session_id)
            .with_for_update()
        )

        if conversation is None:
            try:
                with db.begin_nested():
                    conversation = Conversation(
                        session_id=session_id,
                        user_id=user_id,
                        owner_id=owner_id,
                    )
                    db.add(conversation)
                    db.flush()
                return conversation
            except IntegrityError:
                conversation = db.scalar(
                    select(Conversation)
                    .where(Conversation.session_id == session_id)
                    .with_for_update()
                )
                if conversation is None:
                    raise

        # Never allow one account to access another account's conversation.
        if conversation.user_id is not None:
            if conversation.user_id != user_id:
                raise PermissionError(
                    "Conversation belongs to another user."
                )
        else:
            # Claim an unassigned conversation only when its browser owner matches.
            if not owner_id or conversation.owner_id != owner_id:
                raise PermissionError(
                    "Cannot claim this anonymous conversation."
                )

            conversation.user_id = user_id

        return conversation

    @staticmethod
    def add_message(
        db: Session,
        conversation_id: int,
        role: str,
        content: str,
        products: list | None = None,
    ):
        if role not in {"user", "assistant"}:
            raise ValueError("Role must be user or assistant")

        conversation = db.scalar(
            select(Conversation)
            .where(Conversation.id == conversation_id)
            .with_for_update()
        )

        if conversation is None:
            raise ValueError("Conversation not found")

        last_sequence = db.scalar(
            select(func.max(Message.sequence_number)).where(
                Message.conversation_id == conversation_id
            )
        )

        message = Message(
            conversation_id=conversation_id,
            sequence_number=(last_sequence or 0) + 1,
            role=role,
            content=content,
            products=products,
        )

        db.add(message)
        db.flush()

        return message

    @staticmethod
    def get_messages(db: Session, conversation_id: int):
        return db.scalars(
            select(Message)
            .where(Message.conversation_id == conversation_id)
            .order_by(Message.sequence_number)
        ).all()

    @staticmethod
    def clear_messages(db: Session, conversation_id: int):
        db.query(Message).filter(
            Message.conversation_id == conversation_id
        ).delete(synchronize_session=False)

        db.flush()

    @staticmethod
    def list_conversations(
        db: Session,
        user_id: int,
        limit: int = 50,
        offset: int = 0,
    ):
        return db.scalars(
            select(Conversation)
            .where(
                Conversation.user_id == user_id,
                Conversation.messages.any(),
            )
            .order_by(Conversation.updated_at.desc())
            .limit(limit)
            .offset(offset)
        ).all()

    @staticmethod
    def count_conversations(
        db: Session,
        user_id: int,
    ):
        return db.scalar(
            select(func.count(Conversation.id)).where(
                Conversation.user_id == user_id,
                Conversation.messages.any(),
            )
        ) or 0

    @staticmethod
    def delete_user_conversations(db: Session, user_id: int) -> int:
        """Delete all conversations and messages owned by user_id."""
        conversation_ids = list(
            db.scalars(
                select(Conversation.id).where(Conversation.user_id == user_id)
            ).all()
        )
        if not conversation_ids:
            return 0

        db.query(Message).filter(
            Message.conversation_id.in_(conversation_ids)
        ).delete(synchronize_session=False)

        deleted_count = (
            db.query(Conversation)
            .filter(Conversation.id.in_(conversation_ids))
            .delete(synchronize_session=False)
        )
        db.flush()
        return int(deleted_count or 0)