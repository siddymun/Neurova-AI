import streamlit as st
import base64
import io
import json
import urllib.request
import urllib.error
import speech_recognition as sr
from pathlib import Path
from predict_intent import predict_intent

st.set_page_config(
    page_title="Neurova AI| AI Voice Assistant",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

def ask_qwen(prompt, conversation):

    url = "http://localhost:11434/api/chat"

    messages = [
        {
            "role": message["role"],
            "content": message["content"]
        }
        for message in conversation
        if message["role"] in ("user", "assistant")
    ]

    data = {
        "model": "qwen2.5:0.5b",
        "messages": messages,
        "stream": False
    }

    request_data = json.dumps(data).encode("utf-8")

    request = urllib.request.Request(
        url,
        data=request_data,
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            result = json.loads(response.read().decode("utf-8"))

        return result["message"]["content"]

    except urllib.error.URLError:
        return "Cannot connect to Ollama. Please check whether Ollama is running."

    except Exception as error:
        return f"Qwen error: {error}"


def recognize_audio(audio_file):

    recognizer = sr.Recognizer()

    try:
        with sr.AudioFile(io.BytesIO(audio_file.getvalue())) as source:
            audio = recognizer.record(source)

        return recognizer.recognize_google(
            audio,
            language="en-US"
        )

    except sr.UnknownValueError:
        return "I couldn't understand your speech. Please try again."

    except sr.RequestError:
        return "Speech recognition service is unavailable. Check your internet connection."

    except Exception as error:
        return f"Audio error: {error}"



st.markdown("""
<style>
    
.mic-placeholder {
    height: 48px;
    width: 48px;
    margin-top: 8px;
    border: 1px solid #70418B;
    border-radius: 50%;
    background: linear-gradient(145deg, #24132F, #15101B);
    display: flex;
    align-items: center;
    justify-content: center;
    color: #E7C7FF;
    font-size: 21px;
}


@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

.stApp {
    background:
        radial-gradient(ellipse at 50% 0%, #381044 0%, transparent 36%),
        #08070B;
    color: #F8F3FF;
    font-family: 'Inter', sans-serif;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1050px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

[data-testid="stSidebar"] {
    background: #100D16;
    border-right: 1px solid #30203A;
}

.brand {
    color: #F5D9FF;
    font-size: 12px;
    letter-spacing: 4px;
    font-weight: 700;
}

.topline {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 26px;
}

.status {
    color: #C7A5D7;
    font-size: 12px;
    border: 1px solid #53305E;
    border-radius: 30px;
    padding: 7px 12px;
    background: #1B1021;
}

h1, h2, h3 {
    color: #FFF8FF !important;
}

.subtle {
    color: #A99BAF;
    font-size: 14px;
    line-height: 1.7;
}


.orb-wrap {
    display: flex;
    justify-content: center;
    align-items: center;
    padding: 20px 0;
    background: transparent;
}


.orb-wrap {
    display: flex;
    justify-content: center;
    align-items: center;
    padding: 20px 0;
    background: transparent;
}

.orb-image {
    width: 260px;
    height: 260px;
    display: block;
    object-fit: cover;

    /* Hide the square corners */
    border-radius: 50%;

    /* Rotate the image */
    animation: orb-rotate 12s linear infinite;
    transform-origin: center;

    filter: drop-shadow(0 0 24px rgba(168, 85, 247, 0.45));
}

@keyframes orb-rotate {
    from {
        transform: rotate(0deg);
    }
    to {
        transform: rotate(360deg);
    }
}





.orb {
    width: 170px;
    height: 170px;
    border-radius: 50%;
    background:
        radial-gradient(circle at 32% 25%,
            #FFE8FF 0%, #E8A7FF 9%,
            #BC48FF 26%, #7020D6 48%,
            #241044 70%, #0A0810 78%);
    box-shadow:
        0 0 25px #B832FF80,
        0 0 65px #9B28FF50,
        inset -12px -15px 30px #08030F;
    border: 1px solid #D9A1FF80;
}

.panel {
    background: linear-gradient(145deg, #17121D, #100D14);
    border: 1px solid #33253D;
    border-radius: 20px;
    padding: 22px;
    margin: 12px 0;
}

.feature {
    background: #151019;
    border: 1px solid #35263F;
    border-radius: 15px;
    padding: 17px;
    min-height: 105px;
}

.feature-icon {
    font-size: 22px;
    margin-bottom: 8px;
}

.feature-title {
    color: #F5E9FA;
    font-weight: 600;
    font-size: 14px;
}

.feature-desc {
    color: #A99BAF;
    font-size: 12px;
    margin-top: 5px;
}

div[data-testid="stChatMessage"] {
    background: #17121D;
    border: 1px solid #33253D;
    border-radius: 16px;
    padding: 14px;
}




/* Neurova AI — seamless message bar */
div[data-testid="stChatInput"] {
    background: #100B14 !important;
    border: 1px solid #33213D !important;
    border-radius: 18px !important;
    box-shadow: none !important;
    outline: none !important;
    transition: border-color 0.2s ease;
}

/* Remove the red focus outline */
div[data-testid="stChatInput"]:focus-within {
    border: 1px solid #654177 !important;
    box-shadow: 0 0 12px rgba(168, 85, 247, 0.10) !important;
    outline: none !important;
}

/* Text area */
div[data-testid="stChatInput"] textarea,
div[data-testid="stChatInput"] textarea:focus {
    background: transparent !important;
    color: #F8F3FF !important;
    border: none !important;
    outline: none !important;
    box-shadow: none !important;
    -webkit-box-shadow: none !important;
}

/* Placeholder color — keep the lavender you like */
div[data-testid="stChatInput"] textarea::placeholder {
    color: #B9A6C8 !important;
    opacity: 1 !important;
}

/* Send button */
div[data-testid="stChatInput"] button {
    background: #21152A !important;
    color: #EAD5FF !important;
    border: none !important;
    box-shadow: none !important;
    border-radius: 10px !important;
}

div[data-testid="stChatInput"] button:hover {
    background: #382044 !important;
    color: #FFFFFF !important;
}




.stButton button {
    background: #21152A;
    color: #F9EFFF;
    border: 1px solid #654177;
    border-radius: 13px;
    min-height: 42px;
}

.stButton button:hover {
    border-color: #D18BFF;
    color: white;
}

div[data-testid="stAudioInput"] {
    border: 1px solid #654177;
    border-radius: 14px;
    padding: 12px;
    background: #151019;
}

hr {
    border-color: #302039;
}

footer {
    visibility: hidden;
}


/* Remove Streamlit's red focus and validation outlines */
div[data-testid="stChatInput"],
div[data-testid="stChatInput"]:focus,
div[data-testid="stChatInput"]:focus-within,
div[data-testid="stChatInput"] > div,
div[data-testid="stChatInput"] > div:focus-within {
    outline: none !important;
    box-shadow: none !important;
}

/* Keep the border purple while typing */
div[data-testid="stChatInput"]:focus-within {
    border: 1px solid #654177 !important;
}


</style>
""", unsafe_allow_html=True)

# Session state
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Hi! I'm NEUROVA. You can type a message below. "
                "We'll connect full voice recognition next."
            )
        }
    ]

if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None

# Sidebar

# Sidebar
with st.sidebar:
    st.markdown("## ✦ Neurova AI")
    st.caption("YOUR AI COMPANION")
    st.divider()

    st.markdown("### Explore")
    st.markdown("💬  AI Conversation")
    st.markdown("🎙️  Voice Assistant")
    st.markdown("🧠  Intent Recognition")
    st.markdown("📊  Model Analytics")

    st.divider()

    st.markdown("### 🧠 Model Selection")

    model_choice = st.radio(
    "Choose your AI model",
    ["FNN", "LSTM", "Compare Both", "Qwen Chat"],
    index=0
)
    st.divider()

    # Check FNN model
    if Path("models/fnn_checkpoint_improved.pt").exists():
        st.success("FNN model available")
    else:
        st.warning("FNN model not found")

    # Check LSTM model
    if Path("models/lstm_checkpoint.pt").exists():
        st.success("LSTM model available")
    else:
        st.warning("LSTM model not found")

    st.divider()

    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.last_prediction = None
        st.rerun()


# Header
st.markdown("""
<div class="topline">
   <div class="brand">✦ NEUROVA AI</div>
    <div class="status">● AI WORKSPACE</div>
</div>
""", unsafe_allow_html=True)

st.markdown("## AI Voice Assistant")
st.markdown(
    '<p class="subtle">A more natural way to interact with artificial intelligence.</p>',
    unsafe_allow_html=True
)


# Neurova AI Orb Image

project_folder = Path(__file__).resolve().parent



orb_path = next(
    (p for p in (project_folder / "assests").glob("neurova-orb.*")),
    project_folder / "assests" / "neurova-orb.jpg"
)

if orb_path.exists():
    image_data = base64.b64encode(
        orb_path.read_bytes()
    ).decode("utf-8")

    st.markdown(
        f"""
        <div class="orb-wrap">
            <img
                class="orb-image"
                src="data:image/jpeg;base64,{image_data}"
                alt="Neurova AI particle sphere"
            />
        </div>
        """,
        unsafe_allow_html=True
    )
else:
    st.warning("Image not found: assets/neurova-orb.jpg")

st.markdown(
    '<p style="text-align:center;color:#E7C8F6;'
    'font-size:16px;font-weight:600;">Your assistant is ready</p>',
    unsafe_allow_html=True
)
st.markdown(
    '<p style="text-align:center;color:#94859D;font-size:12px;">'
    'Ask a question or start a voice interaction</p>',
    unsafe_allow_html=True
)

# Feature cards
c1, c2, c3 = st.columns(3)

with c1:
    st.markdown("""
    <div class="feature">
        <div class="feature-icon">🎙️</div>
        <div class="feature-title">Voice Assistant</div>
        <div class="feature-desc">Microphone interface</div>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown("""
    <div class="feature">
        <div class="feature-icon">🧠</div>
        <div class="feature-title">Deep Learning</div>
        <div class="feature-desc">FNN intent recognition</div>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown("""
    <div class="feature">
        <div class="feature-icon">✧</div>
        <div class="feature-title">Smart Interaction</div>
        <div class="feature-desc">Text and voice workflow</div>
    </div>
    """, unsafe_allow_html=True)


# Chat
st.markdown("### 💬 Conversation")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Message bar and microphone button
chat_col, mic_col = st.columns([10, 1])

with chat_col:
    user_input = st.chat_input("Message Neurova AI...")

with mic_col:
    audio_value = st.audio_input(
        "Record voice",
        label_visibility="collapsed"
    )


# Process typed messages

# Process typed messages
if user_input:
    st.session_state.messages.append(
        {"role": "user", "content": user_input}
    )

    try:
        if model_choice == "Qwen Chat":

            reply = ask_qwen(
                user_input,
                st.session_state.messages
            )

        elif model_choice == "FNN":

            result = predict_intent(user_input)

            st.session_state.last_prediction = {
                "FNN": result
            }

            reply = (
                "**FNN Prediction**\n\n"
                f"Predicted intent: **{result['intent'].replace('_', ' ')}**\n\n"
                f"Confidence: **{result['confidence']:.2f}%**"
            )

        elif model_choice == "LSTM":

            from predict_lstm import predict_lstm

            intent, confidence = predict_lstm(user_input)

            st.session_state.last_prediction = {
                "LSTM": {
                    "intent": intent,
                    "confidence": confidence * 100
                }
            }

            reply = (
                "**LSTM Prediction**\n\n"
                f"Predicted intent: **{intent.replace('_', ' ')}**\n\n"
                f"Confidence: **{confidence * 100:.2f}%**"
            )

        else:

            from predict_lstm import predict_lstm

            fnn_result = predict_intent(user_input)
            lstm_intent, lstm_confidence = predict_lstm(user_input)

            st.session_state.last_prediction = {
                "FNN": fnn_result,
                "LSTM": {
                    "intent": lstm_intent,
                    "confidence": lstm_confidence * 100
                }
            }

            reply = (
                "**Model Comparison**\n\n"
                "**FNN**\n\n"
                f"Intent: **{fnn_result['intent'].replace('_', ' ')}**\n\n"
                f"Confidence: **{fnn_result['confidence']:.2f}%**\n\n"
                "---\n\n"
                "**LSTM**\n\n"
                f"Intent: **{lstm_intent.replace('_', ' ')}**\n\n"
                f"Confidence: **{lstm_confidence * 100:.2f}%**"
            )

            if fnn_result["intent"] == lstm_intent:
                reply += "\n\n**Agreement:** Both models predicted the same intent."
            else:
                reply += "\n\n**Agreement:** The models predicted different intents."

    except FileNotFoundError as error:
        reply = f"Model checkpoint not found: {error}"

    except Exception as error:
        reply = f"Prediction error: {error}"

    st.session_state.messages.append(
        {"role": "assistant", "content": reply}
    )

    st.rerun()


# Audio recording feedback
# Audio recording feedback
if audio_value is not None:
    if st.button("Send voice message"):
        with st.spinner("Recognizing your voice..."):
            recognized_text = recognize_audio(audio_value)

        if recognized_text.startswith(
            ("I couldn't understand",
             "Speech recognition service",
             "Audio error")
        ):
            st.warning(recognized_text)

        else:
            st.success(f"Recognized: {recognized_text}")

            st.session_state.messages.append({
                "role": "user",
                "content": recognized_text
            })

            if model_choice == "Qwen Chat":
                with st.spinner("Neurova is thinking..."):
                    reply = ask_qwen(
                        recognized_text,
                        st.session_state.messages
                    )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": reply
                })

                st.rerun()
            else:
                st.info(
                    "Voice recognized! Select Qwen Chat "
                    "for a conversational response."
                )

# Footer
st.markdown("---")
st.markdown(
    '<p style="text-align:center;color:#786A80;font-size:11px;">'
    'NOVA AI · Deep Learning · Intent Recognition</p>',
    unsafe_allow_html=True
)
