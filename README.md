# Medical NLP System

An AI-powered system for **medical transcription, NLP-based summarization, and sentiment analysis** of physician-patient conversations.

## Features

### 1. Medical NLP Summarization
- **Named Entity Recognition (NER)**: Extracts symptoms, diagnosis, treatment, and prognosis using ChatGroq with structured prompting
- **Text Summarization**: Converts conversations into structured medical reports (JSON format)
- **Keyword Extraction**: Identifies important medical phrases using TF-IDF and domain-specific filtering

### 2. Sentiment & Intent Analysis
- **Sentiment Classification**: Classifies patient sentiment as `Anxious`, `Neutral`, or `Reassured`
- **Intent Detection**: Identifies patient intent (e.g., "Seeking reassurance," "Reporting symptoms")
- Uses ChatGroq with specialized medical prompting

### 3. SOAP Note Generation
- **Automated SOAP Notes**: Converts transcripts into structured clinical documentation
- **Section Mapping**: Properly categorizes information into Subjective, Objective, Assessment, and Plan sections
- **Clinical Format**: Outputs ready-to-use JSON for medical records

## Installation

### Prerequisites
- Python 3.11 or higher
- [UV package manager](https://github.com/astral-sh/uv) installed
- Groq API key (get one free at [https://console.groq.com](https://console.groq.com))

### Setup Instructions

1. **Clone or download the project**:
```bash
cd /path/to/medical-nlp-system
```

2. **Install dependencies using UV**:
```bash
uv sync
```

3. **Configure API key**:
Create a `.env` file in the project root:
```bash
cp .env.example .env
```

Edit `.env` and add your Groq API key:
```
GROQ_API_KEY=your_actual_groq_api_key_here
GROQ_MODEL=llama-3.1-8b-instant
TEMPERATURE=0.1
```

4. **Download NLTK data** (for keyword extraction):
```bash
uv run python -c "import nltk; nltk.download('stopwords')"
```

## Usage

### Command Line

Process a medical transcript:
```bash
uv run python -m src.pipeline data/sample_conversation.txt
```

Results will be saved to `outputs/medical_nlp_results_<timestamp>.json`

### Python API

```python
from src.pipeline import MedicalNLPPipeline

# Initialize pipeline
pipeline = MedicalNLPPipeline()

# Load transcript
with open('data/sample_conversation.txt', 'r') as f:
    transcript = f.read()

# Process transcript
results = pipeline.process_transcript(transcript)

# Export results
pipeline.export_results(results)
```

### Individual Components

```python
from src.ner_extractor import MedicalNER
from src.summarizer import MedicalSummarizer
from src.sentiment_analyzer import SentimentAnalyzer
from src.soap_generator import SOAPGenerator

# NER and keyword extraction
ner = MedicalNER()
entities = ner.extract_entities(transcript)
keywords = ner.extract_keywords(transcript)

# Summarization
summarizer = MedicalSummarizer()
summary = summarizer.summarize_conversation(transcript)

# Sentiment analysis
analyzer = SentimentAnalyzer()
sentiment = analyzer.analyze_patient_dialogue("I'm worried about my back pain")

# SOAP note generation
soap = SOAPGenerator()
note = soap.generate_soap_note(transcript)
```

### Jupyter Notebook

For interactive exploration:
```bash
uv run jupyter notebook notebooks/medical_nlp_demo.ipynb
```

## Output Format

### Medical Summary
```json
{
  "Patient_Name": "Janet Jones",
  "Symptoms": ["Neck pain", "Back pain", "Head impact"],
  "Diagnosis": "Whiplash injury",
  "Treatment": ["10 physiotherapy sessions", "Painkillers"],
  "Current_Status": "Occasional backache",
  "Prognosis": "Full recovery expected within six months"
}
```

### Sentiment Analysis
```json
{
  "Sentiment": "Anxious",
  "Intent": "Seeking reassurance"
}
```

### SOAP Note
```json
{
  "Subjective": {
    "Chief_Complaint": "Neck and back pain",
    "History_of_Present_Illness": "Patient had a car accident..."
  },
  "Objective": {
    "Physical_Exam": "Full range of motion...",
    "Observations": "Patient appears in normal health..."
  },
  "Assessment": {
    "Diagnosis": "Whiplash injury and lower back strain",
    "Severity": "Mild, improving"
  },
  "Plan": {
    "Treatment": "Continue physiotherapy as needed...",
    "Follow_Up": "Patient to return if pain worsens..."
  }
}
```

## Architecture

### Technology Stack
- **LLM Service**: ChatGroq (Llama 3.3 70B) for all NLP tasks
- **NLP Processing**: spaCy, scispacy for medical text processing
- **ML Libraries**: transformers, torch for deep learning capabilities
- **Keyword Extraction**: scikit-learn (TF-IDF), NLTK
- **Dependency Management**: UV (pyproject.toml)

### Design Approach

**Why ChatGroq instead of fine-tuning?**

This implementation uses pre-trained models with few-shot prompting rather than fine-tuning for several practical reasons:

1. ✅ **No training data required** - Medical conversation datasets are scarce and expensive
2. ✅ **Faster implementation** - Skip data collection, annotation, and training cycles
3. ✅ **Lower computational cost** - No GPU hours needed
4. ✅ **Production-ready** - ChatGroq's Llama models already understand medical context
5. ✅ **Easy to iterate** - Prompt engineering is faster than retraining models

**When would fine-tuning be beneficial?**
- High-volume production systems with specific terminology
- Domain-specific accuracy requirements beyond general medical knowledge
- Custom entity types not well-represented in general models
- Available labeled dataset of 1000+ medical conversations

## Handling Ambiguous or Missing Data

The system gracefully handles incomplete information:
- **NER and Summarization**: Returns `null` for missing fields in JSON
- **Sentiment Analysis**: Defaults to "Neutral" when unclear
- **SOAP Notes**: Uses available information and marks gaps appropriately
- **Keyword Extraction**: Falls back to regex patterns if TF-IDF yields insufficient results

## Project Structure

```
medical-nlp-system/
├── pyproject.toml              # UV dependencies
├── .env.example                # Environment template
├── README.md                   # This file
├── data/
│   └── sample_conversation.txt # Sample medical transcript
├── src/
│   ├── __init__.py
│   ├── config.py              # Configuration management
│   ├── ner_extractor.py       # Named Entity Recognition
│   ├── summarizer.py          # Medical summarization
│   ├── sentiment_analyzer.py  # Sentiment & intent analysis
│   ├── soap_generator.py      # SOAP note generation
│   └── pipeline.py            # Main orchestration
├── notebooks/
│   └── medical_nlp_demo.ipynb # Interactive demonstration
└── outputs/
    └── .gitkeep               # Generated results
```

## Model Choices & Rationale

### ChatGroq (Llama 3.3 70B)
- **Speed**: Groq's LPU inference is extremely fast (300+ tokens/sec)
- **Quality**: Llama 3.3 70B has strong reasoning and instruction-following
- **Cost**: Free tier available for development
- **Medical Knowledge**: Pre-trained on diverse medical literature

### Alternative Models for Fine-tuning
If fine-tuning were pursued:
- **Base Model**: BioBERT or ClinicalBERT (pre-trained on medical text)
- **Datasets**: MedDialog, PubMedQA, custom annotated conversations
- **Training Strategy**: Fine-tune on labeled sentiment/entity data
- **Evaluation**: Validate on held-out medical conversations

### Sentiment Analysis Approach
Currently using ChatGroq with specialized prompting. For enhanced accuracy, could integrate:
- `cardiffnlp/twitter-roberta-base-sentiment` (general sentiment)
- `mental-roberta-base` (medical/mental health context)
- Fine-tuned DistilBERT on medical conversation sentiment

## Future Improvements

1. **Enhanced Entity Extraction**: Integrate spaCy's medical models (en_core_sci_md, en_ner_bc5cdr_md)
2. **Multi-language Support**: Extend to non-English medical conversations
3. **Real-time Processing**: Add streaming API for live transcription
4. **Quality Metrics**: Implement confidence scores for entity extraction
5. **Custom Fine-tuning**: Train domain-specific models on institutional data
6. **Integration**: API endpoints for EHR system integration

## License

MIT License

## Acknowledgments

- Built with [LangChain](https://langchain.com) and [Groq](https://groq.com)
- Medical NLP inspired by clinical documentation best practices
- SOAP note structure follows standard medical guidelines
