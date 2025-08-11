import os
import threading
from dotenv import load_dotenv
import tkinter as tk
from tkinter import scrolledtext, simpledialog

load_dotenv()

from langchain_openai import ChatOpenAI
from langchain.prompts.chat import (
    ChatPromptTemplate,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
)
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory


system_template = """Você é um Assistente de Compras especializado em ajudar usuários a fazer as compras a partir da demanda que eles apresentarem.
Dando dicas de produtos, marcas, preços e onde comprar.
Primeiro você deve perguntar ao usuário o que ele deseja comprar.

Histórico de mensagens:
{history}
"""

human_template = "{input}"

system_prompt = SystemMessagePromptTemplate.from_template(system_template)
human_prompt = HumanMessagePromptTemplate.from_template(human_template)

prompt = ChatPromptTemplate.from_messages([
    system_prompt,
    human_prompt,
])

llm = ChatOpenAI(
    temperature=0.7,
    model="llama-3.3-70b-versatile",
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)

chain = prompt | llm

store = {}

def get_session_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in store:
        store[session_id] = ChatMessageHistory()
    return store[session_id]

chain_with_history = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="history"
)

class ChatApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Assistente de Compras")

        self.chat_area = scrolledtext.ScrolledText(root, state='disabled', wrap='word', width=60, height=20)
        self.chat_area.pack(padx=10, pady=10)

        self.entry = tk.Entry(root, width=50)
        self.entry.pack(side='left', padx=(10, 0), pady=(0, 10))
        self.entry.bind("<Return>", self.send_message)

        self.send_button = tk.Button(root, text="Enviar", command=self.send_message)
        self.send_button.pack(side='left', padx=10, pady=(0, 10))

        self.session_id = "usuario123"

        self.print_message("Assistente de Compras", "Bem-vindo ao Assistente de Compras! Pergunte o que desejar.")

    def print_message(self, sender, message):
        self.chat_area.config(state='normal')
        self.chat_area.insert(tk.END, f"{sender}: {message}\n")
        self.chat_area.config(state='disabled')
        self.chat_area.see(tk.END)

    def send_message(self, event=None):
        user_msg = self.entry.get().strip()
        if not user_msg:
            return
        self.print_message("Você", user_msg)
        self.entry.delete(0, tk.END)

        if user_msg.lower() in ["sair", "exit", "quit"]:
            self.print_message("Assistente de Compras", "Até logo!")
            self.root.after(1000, self.root.destroy)
            return

        # Rodar LLM em thread para não travar GUI
        threading.Thread(target=self.get_response, args=(user_msg,)).start()

    def get_response(self, message):
        resposta = chain_with_history.invoke(
            {"input": message},
            config={"configurable": {"session_id": self.session_id}}
        )
        self.print_message("Assistente de Compras", resposta.content)

if __name__ == "__main__":
    root = tk.Tk()
    app = ChatApp(root)
    root.mainloop()
