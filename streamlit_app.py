import streamlit as st
import json
from src.pipeline import MedicalNLPPipeline

st.set_page_config(
    page_title="Physician Notetaker",
    page_icon="🏥",
    layout="wide"
)

# Initialize pipeline
@st.cache_resource
def load_pipeline():
    return MedicalNLPPipeline()

pipeline = load_pipeline()

# Title and Layout
st.title("🏥 Physician Notetaker")
st.markdown("Analyze medical conversations to generate **Summaries**, **Sentiment Analysis**, and **SOAP Notes**.")

# Sidebar
with st.sidebar:
    st.header("Input Options")
    input_method = st.radio("Choose input method:", ["Paste Text", "Upload File"])

# Input Section
transcript_text = ""

if input_method == "Paste Text":
    transcript_text = st.text_area("Paste medical transcript here:", height=300)
else:
    uploaded_file = st.file_uploader("Upload transcript (.txt)", type="txt")
    if uploaded_file is not None:
        transcript_text = uploaded_file.read().decode("utf-8")
        st.success("File uploaded successfully!")
        with st.expander("View uploaded content"):
            st.text(transcript_text)

# Analysis Button
if st.button("Run Analysis", type="primary", disabled=not transcript_text):
    with st.spinner("Analyzing transcript..."):
        try:
            # Run pipeline
            results = pipeline.process_transcript(transcript_text)
            
            # Display Results
            st.success("Analysis Complete!")
            
            tab1, tab2, tab3 = st.tabs(["📋 Patient Summary", "Sentiment", "📝 SOAP Note"])
            
            with tab1:
                st.subheader("Patient Summary")
                col1, col2 = st.columns(2)
                
                summary = results.get("medical_summary", {})
                
                with col1:
                    st.markdown(f"**Patient Name:** {summary.get('Patient_Name', 'N/A')}")
                    st.markdown("### Symptoms")
                    for sym in summary.get('Symptoms', []):
                        st.markdown(f"- {sym}")
                    
                    st.markdown("### Diagnosis")
                    st.info(summary.get('Diagnosis', 'N/A'))
                
                with col2:
                    st.markdown("### Treatment")
                    for treat in summary.get('Treatment', []):
                        st.markdown(f"- {treat}")
                    
                    st.markdown("### Prognosis")
                    st.success(summary.get('Prognosis', 'N/A'))
            
            with tab2:
                st.subheader("Sentiment & Intent Analysis")
                sentiment_list = results.get("sentiment_analysis", [])
                
                if not sentiment_list:
                    st.info("No sentiment analysis results found.")
                else:
                    for idx, item in enumerate(sentiment_list):
                        with st.container():
                            st.markdown(f"**Dialogue Segment {idx+1}:**")
                            st.caption(f'"{item.get("dialogue", "")}"')
                            
                            analysis = item.get("analysis", {})
                            s_col1, s_col2 = st.columns(2)
                            with s_col1:
                                st.metric("Sentiment", analysis.get("Sentiment", "Unknown"))
                            with s_col2:
                                st.markdown("**Intent:**")
                                st.write(analysis.get("Intent", "Unknown"))
                            st.divider()
            
            with tab3:
                st.subheader("SOAP Note")
                soap = results.get("soap_note", {})
                
                st.markdown("#### Subjective")
                st.json(soap.get("Subjective", {}))
                
                st.markdown("#### Objective")
                st.json(soap.get("Objective", {}))
                
                st.markdown("#### Assessment")
                st.json(soap.get("Assessment", {}))
                
                st.markdown("#### Plan")
                st.json(soap.get("Plan", {}))
                
        except Exception as e:
            st.error(f"An error occurred: {str(e)}")
