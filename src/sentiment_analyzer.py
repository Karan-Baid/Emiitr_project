from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from src.config import GROQ_API_KEY, DEFAULT_MODEL_CONFIG


class SentimentAnalyzer:
    def __init__(self):
        self.llm = ChatGroq(
            api_key=GROQ_API_KEY,
            **DEFAULT_MODEL_CONFIG
        )
    
    def analyze_sentiment(self, text):
        system_prompt = """You are a medical sentiment analysis expert. Classify patient sentiment as one of:
- Anxious: Patient shows worry, concern, or fear
- Neutral: Patient is calm and matter-of-fact
- Reassured: Patient feels relieved or comforted

Base your classification on the patient's emotional tone and language."""

        user_prompt = f"""Classify the sentiment of this patient dialogue:

"{text}"

Respond with ONLY ONE WORD: Anxious, Neutral, or Reassured"""

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ]
        
        response = self.llm.invoke(messages)
        sentiment = response.content.strip()
        
        valid_sentiments = ["Anxious", "Neutral", "Reassured"]
        for valid in valid_sentiments:
            if valid.lower() in sentiment.lower():
                return valid
        
        return "Neutral"
    
    def detect_intent(self, text):
        system_prompt = """You are a medical intent detection expert. Identify the patient's primary intent from:
- Seeking reassurance
- Reporting symptoms
- Expressing concern
- Asking for clarification
- Confirming understanding
- Describing experience

Choose the most appropriate intent based on context."""

        user_prompt = f"""Identify the intent of this patient dialogue:

"{text}"

Respond with the most appropriate intent phrase from the list above."""

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ]
        
        response = self.llm.invoke(messages)
        return response.content.strip()
    
    def analyze_patient_dialogue(self, text):
        sentiment = self.analyze_sentiment(text)
        intent = self.detect_intent(text)
        
        return {
            "Sentiment": sentiment,
            "Intent": intent
        }
