# Physician Notetaker

A system for analyzing physician-patient conversations to extract medical entities, generate summaries, analyze sentiment, and create SOAP notes.

## Features
- **Medical Summarization**: Extracts patient demographics, symptoms, diagnoses, and treatments.
- **Sentiment & Intent Analysis**: Identifies patient sentiment (e.g., Anxious, Neutral) and underlying intent.
- **SOAP Note Generation**: Automatically formats transcripts into Subjective, Objective, Assessment, and Plan structure.
- **Interactive UI**: A Streamlit-based dashboard for easy uploading and visualization.

## Tech Stack & Rationale
- **LangChain & ChatGroq (Llama 3)**: Used for handling complex NLP tasks like summarization and entity extraction via prompting, avoiding the need for extensive training data.
- **Streamlit**: Provides a lightweight, python-only web interface for interacting with the models.
- **UV**: fast Python package manager for reliable dependency management.
- **spaCy & scikit-learn**: Used for supplementary text processing and keyword extraction.

## Workflow
1.  **Input**: The system accepts a raw text transcript of a medical conversation.
2.  **NER & Processing**: 
    - Extracts named entities (medications, conditions) using LLM prompting.
    - Identifies key medical terms using TF-IDF.
3.  **Analysis**:
    - Generates a clinical summary.
    - Classifies patient sentiment and intent.
    - Constructs a structured SOAP note.
4.  **Output**: Results are displayed in the dashboard or exported as a JSON file.

## Build Instructions

1.  **Clone the Repository**:
    ```bash
    git clone https://github.com/Karan-Baid/Emiitr_project.git
    cd Emiitr_project
    ```

2.  **Install Dependencies**:
    Ensure you have [uv](https://github.com/astral-sh/uv) installed.
    ```bash
    uv sync
    ```

3.  **Configure Environment**:
    Create a `.env` file in the root directory and add your Groq API key:
    ```bash
    GROQ_API_KEY=your_api_key_here
    GROQ_MODEL=llama-3.1-8b-instant
    ```

4.  **Run the Application**:
    ```bash
    uv run streamlit run streamlit_app.py
    ```
    The web interface will open in your browser at `http://localhost:8501`.
