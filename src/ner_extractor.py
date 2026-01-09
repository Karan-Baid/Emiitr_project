import re
import json
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from src.config import GROQ_API_KEY, DEFAULT_MODEL_CONFIG



class MedicalNER:
    def __init__(self):
        self.llm = ChatGroq(
            api_key=GROQ_API_KEY,
            **DEFAULT_MODEL_CONFIG
        )
    
    def extract_entities(self, text):
        system_prompt = """You are a medical NER expert. Extract the following entities from medical conversations:
- Patient_Name: Full name of the patient
- Symptoms: List of all symptoms mentioned
- Diagnosis: Medical diagnosis given
- Treatment: List of treatments including medications and therapies
- Current_Status: Current medical status or ongoing symptoms
- Prognosis: Expected outcome or recovery timeline

Return ONLY a valid JSON object. Use null for missing information."""

        user_prompt = f"""Extract medical entities from this conversation:

{text}

Return JSON in this exact format:
{{
  "Patient_Name": "name or null",
  "Symptoms": ["symptom1", "symptom2"],
  "Diagnosis": "diagnosis or null",
  "Treatment": ["treatment1", "treatment2"],
  "Current_Status": "status or null",
  "Prognosis": "prognosis or null"
}}"""

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ]
        
        response = self.llm.invoke(messages)
        result_text = response.content.strip()
        
        if result_text.startswith("```json"):
            result_text = result_text[7:]
        if result_text.endswith("```"):
            result_text = result_text[:-3]
        result_text = result_text.strip()
        
        import json
        return json.loads(result_text)
    
    def extract_keywords(self, text):
        from sklearn.feature_extraction.text import TfidfVectorizer
        import nltk
        from nltk.corpus import stopwords
        
        try:
            nltk.data.find('corpora/stopwords')
        except LookupError:
            nltk.download('stopwords', quiet=True)
        
        stop_words = set(stopwords.words('english'))
        medical_terms = [
            'whiplash', 'physiotherapy', 'painkillers', 'x-ray', 'injury', 
            'diagnosis', 'treatment', 'recovery', 'pain', 'accident',
            'examination', 'symptoms', 'therapy', 'medication', 'prognosis'
        ]
        
        sentences = text.split('.')
        sentences = [s.strip() for s in sentences if len(s.strip()) > 20]
        
        if len(sentences) < 2:
            sentences = [text]
        
        vectorizer = TfidfVectorizer(
            max_features=20,
            stop_words=list(stop_words),
            ngram_range=(1, 3),
            min_df=1
        )
        
        try:
            vectorizer.fit_transform(sentences)
            keywords = vectorizer.get_feature_names_out()
        except:
            keywords = []
        
        medical_keywords = []
        for keyword in keywords:
            if any(term in keyword.lower() for term in medical_terms):
                medical_keywords.append(keyword)
        
        pattern = r'\b(?:' + '|'.join(medical_terms) + r')[a-z\s]*\b'
        found_terms = re.findall(pattern, text.lower(), re.IGNORECASE)
        found_terms = list(set(found_terms))
        
        all_keywords = list(set(medical_keywords + found_terms))
        return all_keywords[:15]
