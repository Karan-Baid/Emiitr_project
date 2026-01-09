import json
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from src.config import GROQ_API_KEY, DEFAULT_MODEL_CONFIG


class SOAPGenerator:
    def __init__(self):
        self.llm = ChatGroq(
            api_key=GROQ_API_KEY,
            **DEFAULT_MODEL_CONFIG
        )
    
    def generate_soap_note(self, text):
        system_prompt = """You are a medical documentation expert creating SOAP notes.

SOAP Format:
- Subjective: Patient's reported symptoms, complaints, and history
- Objective: Physical examination findings and observable data
- Assessment: Diagnosis, severity, and clinical interpretation
- Plan: Treatment recommendations, follow-up, and next steps

Create a structured, clinical SOAP note from the conversation."""

        user_prompt = f"""Generate a SOAP note from this medical conversation:

{text}

Return ONLY valid JSON in this exact format:
{{
  "Subjective": {{
    "Chief_Complaint": "main complaint",
    "History_of_Present_Illness": "detailed history"
  }},
  "Objective": {{
    "Physical_Exam": "examination findings",
    "Observations": "observable findings"
  }},
  "Assessment": {{
    "Diagnosis": "medical diagnosis",
    "Severity": "severity level"
  }},
  "Plan": {{
    "Treatment": "treatment recommendations",
    "Follow_Up": "follow-up instructions"
  }}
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
