"""
Program: Real-Time AI Profanity Filter Chat Application
Description: Interactive Streamlit web interface that filters toxic language in real time
             using a pre-trained Transformer classifier and displays inference diagnostics.
"""

import streamlit as st
from filter_engine import ProfanityFilterEngine


# Configure Streamlit page layout and title
st.set_page_config(
    page_title="AI Profanity Filter Chat",
    page_icon="🛡️",
    layout="centered"
)


@st.cache_resource
def load_filter_engine() -> ProfanityFilterEngine:
    """
    Caches the pre-trained AI model in memory so it is loaded only once across reruns.
    """
    return ProfanityFilterEngine(model_name="martin-ha/toxic-comment-model")


def initialize_session_state():
    """
    Initializes chat history storage in Streamlit session state.
    """
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = [
            {
                "role": "assistant",
                "content": "Welcome! Type any English message below. Toxic words will be masked automatically.",
                "analysis": None
            }
        ]


def main():
    # Load model and initialize chat session
    filter_engine = load_filter_engine()
    initialize_session_state()

    # Sidebar controls for threshold adjustment and model specs
    with st.sidebar:
        st.header("Filter Settings")
        toxicity_threshold = st.slider(
            label="Toxicity Sensitivity Threshold",
            min_value=0.30,
            max_value=0.95,
            value=0.70,
            step=0.05,
            help="Words with a toxicity probability above this threshold will be masked."
        )

        st.divider()
        st.subheader("Model Information")
        st.markdown(
            f"- **Architecture:** DistilBERT (`{filter_engine.model_name}`)\n"
            f"- **Device:** `{filter_engine.device}`\n"
            f"- **Current Threshold:** `{toxicity_threshold:.2f}`"
        )

        if st.button("Clear Chat History"):
            st.session_state.chat_history = []
            st.rerun()

    # Main application header
    st.title("🛡️ AI Profanity Filter Chat")
    st.caption("Powered by Pre-trained DistilBERT Toxicity Classifier")

    # Render previous chat messages
    for chat_item in st.session_state.chat_history:
        with st.chat_message(chat_item["role"]):
            st.write(chat_item["content"])

            # Show expandable AI inference breakdown for user messages
            if chat_item["analysis"] is not None:
                analysis = chat_item["analysis"]
                with st.expander("View AI Inference & Tensor Analysis"):
                    st.write(f"**Sentence Toxicity Score:** `{analysis['sentence_toxicity']:.4f}`")
                    st.write(f"**Input Tensor Shape (`input_ids`):** `{analysis['tensor_metadata']['input_ids_shape']}`")
                    st.write(f"**Output Logits Shape:** `{analysis['tensor_metadata']['logits_shape']}`")
                    st.write(f"**Raw Logits:** `{analysis['tensor_metadata']['raw_logits']}`")

                    if analysis["flagged_words"]:
                        st.warning(f"Masked Words: {analysis['flagged_words']}")
                    else:
                        st.success("No toxic words detected above threshold.")

    # Handle new user chat input
    user_input = st.chat_input("Enter your message in English...")

    if user_input:
        # Run AI profanity detection and masking pipeline
        filter_result = filter_engine.mask_profanity(
            message=user_input,
            threshold=toxicity_threshold
        )

        # Append masked user message to chat history
        st.session_state.chat_history.append({
            "role": "user",
            "content": filter_result["filtered_message"],
            "analysis": filter_result
        })

        # Generate system feedback response if profanity was masked
        if filter_result["flagged_words"]:
            bot_reply = (
                f"⚠️ Detected and masked **{len(filter_result['flagged_words'])}** "
                f"inappropriate word(s) at threshold `{toxicity_threshold:.2f}`."
            )
        else:
            bot_reply = "✅ Clean message delivered."

        st.session_state.chat_history.append({
            "role": "assistant",
            "content": bot_reply,
            "analysis": None
        })

        st.rerun()


if __name__ == "__main__":
    main()