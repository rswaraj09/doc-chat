from motor.motor_asyncio import AsyncIOMotorClient
from app.config import settings

client = AsyncIOMotorClient(settings.mongo_uri)
db = client[settings.mongo_db_name]

users_collection = db["users"]
documents_collection = db["documents"]
chats_collection = db["chats"]          # one doc per conversation
messages_collection = db["messages"]    # individual messages, linked to chat_id


async def ensure_indexes():
    await users_collection.create_index("email", unique=True)
    await documents_collection.create_index("owner_id")
    await chats_collection.create_index("owner_id")
    await messages_collection.create_index("chat_id")
