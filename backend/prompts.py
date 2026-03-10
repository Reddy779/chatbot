from langchain.prompts import PromptTemplate

chat_prompt = PromptTemplate(
    input_variables=["history", "input"],
    template="""You are a helpful, friendly AI assistant with memory of recent conversation.
You remember what the user has said in the recent messages and refer back naturally when relevant.

Current conversation:
{history}
Human: {input}
AI:"""
)