
from datetime import datetime, timezone

from history.database.connection import SessionLocal
from history.repositories.history_repository import HistoryRepository


class HistoryService:

    @staticmethod
    def save_turn(
        session_id: str,
        user_message: str,
        assistant_message: str,
        user_id: int,
        owner_id: str | None = None,
        products: list | None = None,
    ):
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

    @staticmethod
    def get_history(
        session_id: str,
        user_id: int,
    ):
        with SessionLocal() as db:
            conversation = HistoryRepository.get_conversation(
                db=db,
                session_id=session_id,
                user_id=user_id,
            )

            if conversation is None:
                return []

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

    @staticmethod
    def clear_history(
        session_id: str,
        user_id: int,
    ):
        with SessionLocal.begin() as db:
            conversation = HistoryRepository.get_conversation(
                db=db,
                session_id=session_id,
                user_id=user_id,
            )

            if conversation is None:
                return False

            HistoryRepository.clear_messages(db, conversation.id)
            conversation.title = None
            conversation.updated_at = datetime.now(timezone.utc)

            return True

    @staticmethod
    def list_conversations(
        user_id: int,
        limit: int = 50,
        offset: int = 0,
    ):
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
