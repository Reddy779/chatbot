import uuid
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from schemas import ChatRequest, ChatResponse, NewSessionResponse, HistoryResponse
from chains import get_or_create_chain, get_history, get_history_length, delete_session, list_sessions
from config import WINDOW_SIZE

app = FastAPI(title="Chatbot with LangChain Memory")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def root():
    return {"status": "ok", "message": "Chatbot API is running"}


@app.post("/session/new", response_model=NewSessionResponse)
def new_session():
    """Create a new chat session and return its ID."""
    session_id = str(uuid.uuid4())
    get_or_create_chain(session_id)
    return {"session_id": session_id}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    """Send a message and get a reply. Memory is managed per session."""
    session_id = req.session_id or str(uuid.uuid4())

    try:
        chain = get_or_create_chain(session_id)
        reply = chain.predict(input=req.message)
        history_length = get_history_length(chain)

        return ChatResponse(
            session_id=session_id,
            reply=reply.strip(),
            memory_window=WINDOW_SIZE,
            history_length=history_length,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/session/{session_id}/history", response_model=HistoryResponse)
def session_history(session_id: str):
    """Return the memory buffer for a session."""
    if session_id not in list_sessions():
        raise HTTPException(status_code=404, detail="Session not found")

    return HistoryResponse(
        session_id=session_id,
        history=get_history(session_id)
    )


@app.delete("/session/{session_id}")
def remove_session(session_id: str):
    """Clear memory and remove a session."""
    delete_session(session_id)
    return {"deleted": session_id}


@app.get("/sessions")
def all_sessions():
    """List all active session IDs."""
    sessions = list_sessions()
    return {"sessions": sessions, "count": len(sessions)}