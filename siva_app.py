
import streamlit as st
import json
import re
import torch

from difflib import SequenceMatcher
from model_architecture import SivaWordGPT


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Siva Word GPT",
    page_icon="🧠",
    layout="wide"
)


# ==========================================
# COLOUR THEME
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #FFEFD2;
    color: #263238;
}

[data-testid="stSidebar"] {
    background-color: #6AB0AF;
}

[data-testid="stChatMessage"] {
    background-color: #FFF2A5;
    border-radius: 15px;
    padding: 15px;
    margin-bottom: 12px;
}

.stChatInput textarea {
    background-color: #FFFFFF !important;
    color: #263238 !important;
}

.stButton button {
    background-color: #F5A89A;
    color: #263238;
    border-radius: 10px;
    border: none;
    font-weight: bold;
}

.stButton button:hover {
    background-color: #FFF2A5;
    color: #263238;
}

h1, h2, h3 {
    color: #263238;
}

.metric-card {
    background-color: #FFF2A5;
    padding: 15px;
    border-radius: 12px;
    text-align: center;
    margin-bottom: 10px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD MODEL AND DATA
# ==========================================

@st.cache_resource
def load_system():

    with open("siva_personal_dataset_v2.json", "r") as f:
        dataset = json.load(f)

    with open("siva_word_tokenizer_v2.json", "r") as f:
        tokenizer = json.load(f)

    with open("siva_word_config_v2.json", "r") as f:
        config = json.load(f)

    word_to_id = tokenizer["word_to_id"]
    id_to_word = tokenizer["id_to_word"]

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = SivaWordGPT(
        vocab_size=config["vocab_size"],
        embedding_dim=config["embedding_dim"],
        num_heads=config["num_heads"],
        num_layers=config["num_layers"],
        block_size=config["block_size"]
    ).to(device)

    model.load_state_dict(
        torch.load(
            "siva_word_gpt_v2.pth",
            map_location=device,
            weights_only=True
        )
    )

    model.eval()

    return dataset, tokenizer, config, model, device


try:
    dataset, tokenizer, config, model, DEVICE = load_system()
    SYSTEM_READY = True

except Exception as e:
    SYSTEM_READY = False
    st.error(f"Could not load Siva Word GPT: {e}")
    st.stop()


word_to_id = tokenizer["word_to_id"]
id_to_word = tokenizer["id_to_word"]

PAD_ID = word_to_id["<PAD>"]
UNK_ID = word_to_id["<UNK>"]
EOS_ID = word_to_id["<EOS>"]


# ==========================================
# TEXT PROCESSING
# ==========================================

def tokenize(text):
    return re.findall(r"\w+", text.lower())


def normalize(text):

    stop_words = {
        "what", "is", "my", "who", "the",
        "a", "an", "am", "are", "was",
        "were", "do", "does", "did",
        "tell", "me", "about", "please",
        "which", "how", "can"
    }

    words = tokenize(text)

    return " ".join(
        word for word in words
        if word not in stop_words
    )


# ==========================================
# PERSONAL KNOWLEDGE RETRIEVAL
# ==========================================

def retrieve_answer(question):

    query = normalize(question)
    query_words = set(tokenize(query))

    if not query_words:
        return None, 0

    best_record = None
    best_score = 0
    second_score = 0

    for record in dataset:

        stored_question = normalize(record["question"])
        stored_words = set(tokenize(stored_question))

        if not stored_words:
            continue

        overlap = len(query_words & stored_words)

        precision = overlap / len(query_words)
        recall = overlap / len(stored_words)

        if precision + recall == 0:
            f1 = 0
        else:
            f1 = (
                2 * precision * recall
                / (precision + recall)
            )

        similarity = SequenceMatcher(
            None,
            query,
            stored_question
        ).ratio()

        score = (0.65 * f1) + (0.35 * similarity)

        if query == stored_question:
            score = 1.0

        if score > best_score:
            second_score = best_score
            best_score = score
            best_record = record

        elif score > second_score:
            second_score = score

    if best_record is None:
        return None, best_score

    if best_score >= 0.62 and (
        best_score - second_score >= 0.08
        or best_score == 1.0
    ):
        return best_record["answer"], best_score

    return None, best_score


# ==========================================
# TRANSFORMER GENERATION
# ==========================================

def encode(text):

    tokens = re.findall(
        r"<(?:PAD|UNK|EOS)>|\w+|[^\w\s]",
        text.upper()
    )

    return [
        word_to_id.get(token, UNK_ID)
        for token in tokens
    ]


def decode(token_ids):

    words = []

    for token_id in token_ids:

        if token_id == EOS_ID:
            break

        if token_id in (PAD_ID, UNK_ID):
            continue

        words.append(id_to_word[str(token_id)])

    return " ".join(words)


def generate_answer(question, max_new_tokens=30):

    prompt = question + " ANSWER:"

    input_ids = encode(prompt)

    input_tensor = torch.tensor(
        [input_ids],
        dtype=torch.long,
        device=DEVICE
    )

    generated = []

    with torch.no_grad():

        for _ in range(max_new_tokens):

            input_crop = input_tensor[:, -config["block_size"]:]

            logits, _ = model(input_crop)

            next_token = torch.argmax(
                logits[:, -1, :],
                dim=-1
            )

            token_id = next_token.item()

            if token_id == EOS_ID:
                break

            generated.append(token_id)

            input_tensor = torch.cat(
                [input_tensor, next_token.unsqueeze(0)],
                dim=1
            )

    return decode(generated)


# ==========================================
# HYBRID CHAT
# ==========================================

def hybrid_chat(question):

    answer, confidence = retrieve_answer(question)

    if answer is not None:
        return answer, "Personal Knowledge Retrieval"

    return (
        "I don't have this information in my personal knowledge yet.",
        "Information Not Found"
    )


# ==========================================
# SESSION HISTORY
# ==========================================

if "messages" not in st.session_state:
    st.session_state.messages = []


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.title("🧠 Siva Word GPT")

    st.caption("Your Personal AI Assistant")

    st.divider()

    st.subheader("Model Information")

    st.write("**Model:** Siva Word GPT V2")
    st.write(f"**Dataset:** {len(dataset)} records")
    st.write(f"**Vocabulary:** {config['vocab_size']}")
    st.write(f"**Parameters:** {config['parameters']:,}")
    st.write(f"**Layers:** {config['num_layers']}")
    st.write(f"**Attention Heads:** {config['num_heads']}")
    st.write(f"**Device:** {DEVICE.upper()}")

    st.divider()

    st.subheader("System Status")

    st.success("Model Loaded")
    st.success("Retrieval Ready")
    st.success("Transformer Ready")

    st.divider()

    if st.button("🗑️ Clear Conversation", use_container_width=True):

        st.session_state.messages = []
        st.rerun()

    st.caption("Siva Word GPT | Personal AI Project")


# ==========================================
# MAIN CHAT INTERFACE
# ==========================================

st.title("🧠 Siva Word GPT")

st.markdown(
    "### Your Personal AI Assistant"
)

st.write(
    "Ask questions about your personal information, "
    "education, friends, interests and projects."
)

st.divider()


# ==========================================
# WELCOME MESSAGE
# ==========================================

if not st.session_state.messages:

    st.markdown(
        """
        <div class="metric-card">
            <h3>Welcome to Siva Word GPT!</h3>
            <p>Your personal AI assistant is ready.</p>
            <p>Start a conversation below.</p>
        </div>
        """,
        unsafe_allow_html=True
    )


# ==========================================
# DISPLAY CHAT HISTORY
# ==========================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant" and "source" in message:

            st.caption(f"Source: {message['source']}")


# ==========================================
# CHAT INPUT
# ==========================================

user_input = st.chat_input(
    "Ask Siva Word GPT something..."
)

if user_input:

    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):

        with st.spinner("Siva GPT is thinking..."):

            answer, source = hybrid_chat(user_input)

        st.markdown(answer)

        st.caption(f"Source: {source}")

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "source": source
    })
