
from datetime import datetime, timezone

from sqlalchemy.exc import SQLAlchemyError

from backend.config import logger
from history.database.connection import SessionLocal
from history.repositories.history_repository import HistoryRepository


class HistoryService:

    @staticmethod
    def verify_conversation_access(
        session_id: str,
        user_id: int,
        owner_id: str | None = None,
    ) -> bool:
        """
        Return True if the conversation exists and is accessible/claimable by
        the user, False if no conversation exists yet, or raise PermissionError
        if it belongs to another user or cannot be claimed anonymously.
        """
        try:
            with SessionLocal() as db:
                conversation = HistoryRepository.get_conversation(
                    db=db,
                    session_id=session_id,
                )

                if conversation is None:
                    return False

                if conversation.user_id is not None:
                    if conversation.user_id != user_id:
                        raise PermissionError(
                            "Conversation belongs to another user."
                        )
                    return True

                if not owner_id or conversation.owner_id != owner_id:
                    raise PermissionError(
                        "Cannot claim this anonymous conversation."
                    )

                return True
        except SQLAlchemyError as error:
            logger.error(
                "Database operation failed | operation=verify_conversation_access | error=%s",
                type(error).__name__,
            )
            raise

    @staticmethod
    def save_turn(
        session_id: str,
        user_message: str,
        assistant_message: str,
        user_id: int,
        owner_id: str | None = None,
        products: list | None = None,
    ):
        try:
            with SessionLocal.begin() as db:
                conversation = HistoryRepository.get_or_create_conversation(
                    db=db,
                    session_id=session_id,
                    user_id=user_id,
                    owner_id=owner_id,
                )

                if not conversation.title:
                    conversation.title = user_message.strip()[:60]

                HistoryRepository.add_message(
                    db, conversation.id, "user", user_message
                )

                HistoryRepository.add_message(
                    db,
                    conversation.id,
                    "assistant",
                    assistant_message,
                    products=products or [],
                )

                conversation.updated_at = datetime.now(timezone.utc)
        except SQLAlchemyError as error:
            logger.error(
                "Database operation failed | operation=save_turn | error=%s",
                type(error).__name__,
            )
            raise

    @staticmethod
    def get_history(
        session_id: str,
        user_id: int,
    ):
        try:
            with SessionLocal() as db:
                conversation = HistoryRepository.get_conversation(
                    db=db,
                    session_id=session_id,
                )

                if conversation is None:
                    return []

                if conversation.user_id != user_id:
                    raise PermissionError(
                        "You do not have access to this conversation."
                    )

                messages = HistoryRepository.get_messages(
                    db, conversation.id
                )

                history = []

                for message in messages:
                    if message.role == "user":
                        history.append({
                            "user": message.content,
                            "assistant": "",
                            "products": [],
                        })

                    elif message.role == "assistant":
                        if history:
                            history[-1]["assistant"] = message.content
                            history[-1]["products"] = message.products or []
                        else:
                            history.append({
                                "user": "",
                                "assistant": message.content,
                                "products": message.products or [],
                            })

                return history
        except SQLAlchemyError as error:
            logger.error(
                "Database operation failed | operation=get_history | error=%s",
                type(error).__name__,
            )
            raise

    @staticmethod
    def clear_history(
        session_id: str,
        user_id: int,
    ):
        try:
            with SessionLocal.begin() as db:
                conversation = HistoryRepository.get_conversation(
                    db=db,
                    session_id=session_id,
                )

                if conversation is None:
                    return False

                if conversation.user_id != user_id:
                    raise PermissionError(
                        "You do not have access to this conversation."
                    )

                HistoryRepository.clear_messages(db, conversation.id)
                conversation.title = None
                conversation.updated_at = datetime.now(timezone.utc)

                return True
        except SQLAlchemyError as error:
            logger.error(
                "Database operation failed | operation=clear_history | error=%s",
                type(error).__name__,
            )
            raise

    @staticmethod
    def clear_all_history(user_id: int) -> int:
        """Delete all persisted conversations belonging to user_id."""
        try:
            with SessionLocal.begin() as db:
                return HistoryRepository.delete_user_conversations(
                    db=db,
                    user_id=user_id,
                )
        except SQLAlchemyError as error:
            logger.error(
                "Database operation failed | operation=clear_all_history | error=%s",
                type(error).__name__,
            )
            raise

    @staticmethod
    def list_conversations(
        user_id: int,
        limit: int = 50,
        offset: int = 0,
    ):
        try:
            with SessionLocal() as db:
                conversations = HistoryRepository.list_conversations(
                    db=db,
                    user_id=user_id,
                    limit=limit,
                    offset=offset,
                )

                total = HistoryRepository.count_conversations(
                    db=db,
                    user_id=user_id,
                )

                return {
                    "conversations": [
                        {
                            "session_id": conversation.session_id,
                            "title": conversation.title or "New Chat",
                            "created_at": conversation.created_at,
                            "updated_at": conversation.updated_at,
                        }
                        for conversation in conversations
                    ],
                    "total_conversations": total,
                }
        except SQLAlchemyError as error:
            logger.error(
                "Database operation failed | operation=list_conversations | error=%s",
                type(error).__name__,
            )
            raise
