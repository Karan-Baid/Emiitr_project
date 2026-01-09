import json
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from src.config import GROQ_API_KEY, DEFAULT_MODEL_CONFIG


class MedicalSummarizer:
    def __init__(self):
        self.llm = ChatGroq(
            api_key=GROQ_API_KEY,
            **DEFAULT_MODEL_CONFIG
        )
    
    def summarize_conversation(self, text):
        system_prompt = """You are a medical documentation expert. Create a structured summary from physician-patient conversations.

Extract and organize:
- Patient name
- All symptoms reported
- Diagnosis given
- Treatments prescribed or recommended
- Current medical status
- Prognosis or expected outcome

Handle missing information by using null. Be precise and clinical."""

        user_prompt = f"""Summarize this medical conversation into structured JSON:

{text}

Return ONLY valid JSON in this exact format:
{{
  "Patient_Name": "name",
  "Symptoms": ["symptom1", "symptom2"],
  "Diagnosis": "diagnosis",
  "Treatment": ["treatment1", "treatment2"],
  "Current_Status": "current status",
  "Prognosis": "expected outcome"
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
