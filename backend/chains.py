from langchain_groq import ChatGroq
from langchain.memory import ConversationBufferWindowMemory
from langchain.chains import ConversationChain

from config import MODEL_NAME, TEMPERATURE, WINDOW_SIZE
from prompts import chat_prompt

sessions: dict[str, ConversationChain] = {}

def get_or_create_chain(session_id: str) -> ConversationChain:
    """Return existing chain for session or create a fresh one."""
    if session_id not in sessions:
        llm = ChatGroq(model=MODEL_NAME, temperature=TEMPERATURE)
        memory = ConversationBufferWindowMemory(k=WINDOW_SIZE, return_messages=False)
        chain = ConversationChain(llm=llm, memory=memory, prompt=chat_prompt, verbose=False)
        sessions[session_id] = chain
    return sessions[session_id]


def get_history(session_id: str) -> list[dict]:
    """Parse memory buffer into a list of {role, content} dicts."""
    chain = sessions[session_id]
    mem_vars = chain.memory.load_memory_variables({})
    history_text = mem_vars.get("history", "")

    messages = []
    for line in history_text.split("\n"):
        line = line.strip()
        if line.startswith("Human:"):
            messages.append({"role": "user", "content": line[6:].strip()})
        elif line.startswith("AI:"):
            messages.append({"role": "assistant", "content": line[3:].strip()})
    return messages

""" [
    {"role": "user",      "content": "My name is Dhanush"},
    {"role": "assistant", "content": "Nice to meet you Dhanush"},
    {"role": "user",      "content": "I love Bike"},
    {"role": "assistant", "content": "That's great!"},
] """

def get_history_length(chain: ConversationChain) -> int:
    """Count how many Human turns are stored in memory."""
    mem_vars = chain.memory.load_memory_variables({})
    history_text = mem_vars.get("history", "")
    return history_text.count("Human:") if history_text else 0


def delete_session(session_id: str) -> bool:
    """Delete a session and clear its memory. Returns True if it existed."""
    if session_id in sessions:
        del sessions[session_id]
        return True
    return False


def list_sessions() -> list[str]:
    """Return all active session IDs."""
    return list(sessions.keys())