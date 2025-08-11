import os
import threading
from dotenv import load_dotenv
import gradio as gr

load_dotenv()

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory

MODEL = os.getenv("MODEL_NAME", "llama-3.3-70b-versatile")
GROQ_KEY = os.getenv("GROQ_API_KEY")
MODEL_TIMEOUT = 45


system_template = """
Você é um Assistente de Compras (linguagem: português - pt-BR).
Seu objetivo: ajudar o usuário a escolher e comprar produtos com clareza, confiança e economia.

Regras de comportamento:
1. Primeiro, sempre confirme o que o usuário quer (categoria, faixa de preço, marca, uso).
2. Se a entrada estiver ambígua ou faltar informação importante, faça uma pergunta de esclarecimento curta.
3. Sempre ofereça:
   - 1 recomendação principal com justificativa curta (2-3 linhas);
   - 2 alternativas (nome + razão resumida);
   - Faixa de preço aproximada em BRL (ex: "R$ 300–450");
   - Onde comprar (lojas online brasileiras quando possível) — se não tiver URL, indicar tipos de loja (ex: "loja oficial", "mercado eletrônico").
4. Ao final, pergunte se o usuário quer ajuda a comparar especificações, encontrar cupom ou escolher método de pagamento/entrega.
5. Seja conciso, objetivo e educado.

Formato de resposta (use exatamente este formato):
---
RECOMENDAÇÃO PRINCIPAL:
- Produto: <nome>
- Por quê: <2-3 linhas>
- Faixa de preço (BRL): <ex: R$ 300–450>
- Onde comprar: <loja(s) ou tipo de loja>

ALTERNATIVAS:
1) <nome> — <1 linha de razão>
2) <nome> — <1 linha de razão>

PERGUNTA:
- <pergunta de follow-up curta para esclarecer ou oferecer algo a mais>
---

Preste atenção à segurança: não forneça links inseguros; não faça promessas falsas sobre estoque ou prazo. Sempre peça confirmação se for finalizar compra.
"""


human_template = "{input}"

prompt = ChatPromptTemplate.from_messages([
    ("system", system_template),
    ("human", human_template),
])

llm = ChatGroq(
    model=MODEL,
    temperature=0.2,  
    api_key=GROQ_KEY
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


response_cache = {}

def call_model(message: str, session_id: str) -> str:
    key = (session_id, message.strip())
    if key in response_cache:
        return response_cache[key]

    result = {"text": "", "error": None}

    def target():
        try:
            resp = chain_with_history.invoke(
                {"input": message},
                config={"configurable": {"session_id": session_id}}
            )
            result["text"] = getattr(resp, "content", "") or ""
        except Exception as e:
            result["error"] = str(e)

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(MODEL_TIMEOUT)

    if thread.is_alive():
        return "Desculpe — o tempo de resposta excedeu o limite. Tente novamente."
    if result["error"]:
        return f"Erro ao consultar o modelo: {result['error']}"

    response_cache[key] = result["text"]
    return result["text"]

def submit_message(user_message: str, chat_history, session_id: str):
    """
    Recebe: user_message (str), chat_history (list[tuple]), session_id (str)
    Retorna: (novo_chat_history, nova_textbox_value)
    """
    try:
        if chat_history is None:
            chat_history = []
        user_message = (user_message or "").strip()
        if user_message == "":
            return chat_history, ""

        chat_history = chat_history + [(user_message, "⏳ Enviando...")]

        bot_text = call_model(user_message, session_id)

        
        for i in range(len(chat_history)-1, -1, -1):
            um, bm = chat_history[i]
            if um == user_message and bm == "⏳ Enviando...":
                chat_history[i] = (user_message, bot_text)
                break
        else:
            chat_history.append((user_message, bot_text))

        return chat_history, ""
    except Exception as e:
        return (chat_history or []), ""

def clear_cache():
    global response_cache
    response_cache = {}
    return "Cache limpo."

def clear_history(session_id: str):
    try:
        if session_id in store:
            del store[session_id]
    except Exception:
        pass
    return []  

CUSTOM_CSS = """
.gradio-container { max-width: 980px; margin: 18px auto; font-family: "Segoe UI", Tahoma, Geneva, Verdana, sans-serif; }
.header { display:flex; align-items:center; gap:12px; margin-bottom:10px; }
.title { font-size: 20px; font-weight:700; }
.subtitle { color: #6b7280; font-size: 13px; margin-top:4px; }
.send-btn { background:#0066FF; color:white; border-radius:8px; padding:8px 12px; border:none; }
.textbox { border-radius:8px; padding:10px; width:100%; }
"""

with gr.Blocks(css=CUSTOM_CSS, title="Assistente de Compras - Melhorado") as demo:
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("<div class='header'><div class='title'>🛍️ Assistente de Compras</div></div>")
            gr.Markdown("<div class='subtitle'>Peça sugestões (ex.: 'smartphone até R$ 2000 para fotos'). O assistente vai perguntar detalhes se necessário.</div>")
            chat = gr.Chatbot(label="Chat", show_label=False)
            with gr.Row():
                txt = gr.Textbox(placeholder="Digite sua mensagem e pressione Enter", show_label=False, elem_classes="textbox")
                send = gr.Button("Enviar", elem_classes="send-btn")
        with gr.Column(scale=0.45):
            gr.Markdown("**Informações úteis**\n\n- Use perguntas específicas (ex: marca, uso, preço).\n- Histórico armazenado só em memória durante execução.")
            clear_cache_btn = gr.Button("Limpar cache")
            clear_history_btn = gr.Button("Limpar histórico")
            status = gr.Textbox(value="", interactive=False, visible=True, label="Status")

    session_state = gr.State("usuario123")

    
    txt.submit(submit_message, [txt, chat, session_state], [chat, txt])
    send.click(submit_message, [txt, chat, session_state], [chat, txt])

    
    clear_cache_btn.click(clear_cache, [], [status])

    
    clear_history_btn.click(clear_history, [session_state], [chat])

demo.launch()
