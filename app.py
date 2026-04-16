import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from transformers import BartTokenizer, BartForConditionalGeneration
from textrank_summarizer import TextRankSummarizer

# ==========================================
# Model Loading
# ==========================================
@st.cache_resource
def load_t5():
    tokenizer = AutoTokenizer.from_pretrained("./my_custom_t5")
    model = AutoModelForSeq2SeqLM.from_pretrained("./my_custom_t5")
    return tokenizer, model

@st.cache_resource
def load_bart():
    tokenizer = BartTokenizer.from_pretrained("./my_custom_bart")
    model = BartForConditionalGeneration.from_pretrained("./my_custom_bart")
    return tokenizer, model

@st.cache_resource
def load_textrank():
    # Extracts the top 3 sentences
    return TextRankSummarizer(top_n=3, lemmatize=True, min_sentence_len=5)

# Try loading models to prevent app crash if folders are missing
try:
    t5_tokenizer, t5_model = load_t5()
    t5_ready = True
except Exception:
    t5_ready = False

try:
    bart_tokenizer, bart_model = load_bart()
    bart_ready = True
except Exception:
    bart_ready = False

textrank_summarizer = load_textrank()


# ==========================================
# Web UI Layout
# ==========================================
st.set_page_config(page_title="NLP Summarizer", page_icon="📝", layout="wide")
st.title("📝 NLP Text Summarizer")


st.sidebar.title("⚙️ Engine Console")
st.sidebar.write("Select the underlying AI model to generate the summary: ")

model_choice = st.sidebar.selectbox(
    "Choose NLP Engine: ",
    ("T5 Module", "BART Module", "TextRank Module")
)

# Main input
article_text = st.text_area("Paste your article text here: ", height=250)

# ==========================================
# Core Processing Logic
# ==========================================
if st.button("Generate Summary"):
    if article_text.strip() == "":
        st.warning("Please paste an article first!")
    else:
        st.info(f"Currently processing using: **{model_choice}**")
        
        with st.spinner("AI is analyzing the text"):
            device = "cuda" if torch.cuda.is_available() else "cpu"
            final_summary = ""

            if model_choice == "T5 Module":
                if t5_ready:
                    t5_model.to(device)
                    t5_input = "summarize: " + article_text
                    inputs = t5_tokenizer(t5_input, return_tensors="pt", max_length=512, truncation=True).to(device)
                    summary_ids = t5_model.generate(
                        inputs["input_ids"], max_length=120, min_length=50, num_beams=4, early_stopping=True
                    )
                    final_summary = t5_tokenizer.decode(summary_ids[0], skip_special_tokens=True)
                else:
                    st.error("T5 Model not found. Did you finish training?")

            elif model_choice == "BART Module":
                 if bart_ready:
                    bart_model.to(device)
                    inputs = bart_tokenizer(article_text, return_tensors="pt", max_length=512, truncation=True).to(device)
                    summary_ids = bart_model.generate(
                        inputs["input_ids"], max_length=120, min_length=50, num_beams=4, early_stopping=True
                    )
                    final_summary = bart_tokenizer.decode(summary_ids[0], skip_special_tokens=True)
                 else:
                     st.error("BART Model not found. Did you finish training?")

            elif model_choice == "TextRank Module":
                final_summary = textrank_summarizer.summarize(article_text)
            
            # Display Result
            if final_summary:
                st.subheader("Final Generated Summary: ")
                st.success(final_summary)