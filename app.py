
import streamlit as st
from pypdf import PdfReader
from openai import OpenAI
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()

# NVIDIA API Key
api_key = os.getenv("NVIDIA_API_KEY")

if not api_key:
    st.error("NVIDIA API Key not found. Please check your .env file.")
    st.stop()

# NVIDIA API Configuration
client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=api_key
)

MODEL = "meta/llama-3.1-70b-instruct"

# Page configuration
st.set_page_config(
    page_title="Gen AI Study Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Gen AI Study Assistant")
st.write("Upload your PDF and ask questions from your document.")

st.divider()

# Upload PDF
uploaded_file = st.file_uploader(
    "Upload your PDF file",
    type=["pdf"]
)

# PDF processing
if uploaded_file:

    try:
        reader = PdfReader(uploaded_file)

        pdf_text = ""

        for page in reader.pages:
            extracted_text = page.extract_text()

            if extracted_text:
                pdf_text += extracted_text + "\n"

        if not pdf_text.strip():
            st.error("No readable text found in PDF.")
            st.stop()

        st.success("PDF uploaded successfully!")

        st.write("Total Pages:", len(reader.pages))

        st.write("Total Words:", len(pdf_text.split()))

        st.divider()

        # Ask Question
        st.subheader("Ask Your Question")

        question = st.text_area(
            "Enter your question here:"
        )

        if st.button("Generate Answer"):

            if question.strip():

                prompt = f"""
You are an AI Study Assistant.

Answer the student's question using ONLY
the information provided in the PDF.

Instructions:
1. Explain in simple language.
2. Give detailed answers.
3. Use headings and bullet points.
4. Answer in the language requested by the student.
5. Do not make up information.
6. If the answer is not in the PDF,
   say that the information is not available.

PDF CONTENT:
{pdf_text[:40000]}

STUDENT QUESTION:
{question}
"""

                with st.spinner("NVIDIA AI is generating answer..."):

                    try:

                        response = client.chat.completions.create(
                            model=MODEL,
                            messages=[
                                {
                                    "role": "user",
                                    "content": prompt
                                }
                            ],
                            temperature=0.3,
                            max_tokens=2000
                        )

                        answer = response.choices[0].message.content

                        st.subheader("📖 Generated Answer")

                        st.markdown(answer)

                    except Exception as e:
                        st.error(f"NVIDIA API Error: {e}")

            else:
                st.warning("Please enter a question.")

    except Exception as e:
        st.error(f"PDF Error: {e}")

else:
    st.info("Please upload a PDF to start.")

st.divider()

st.caption("Powered by NVIDIA NIM | Python | Streamlit")
