import json
from datetime import datetime
from pathlib import Path

from src.ner_extractor import MedicalNER
from src.summarizer import MedicalSummarizer
from src.sentiment_analyzer import SentimentAnalyzer
from src.soap_generator import SOAPGenerator


class MedicalNLPPipeline:
    def __init__(self):
        self.ner = MedicalNER()
        self.summarizer = MedicalSummarizer()
        self.sentiment_analyzer = SentimentAnalyzer()
        self.soap_generator = SOAPGenerator()
    
    def process_transcript(self, text):
        print("Starting medical NLP pipeline...")
        
        print("\n1. Extracting medical entities (NER)...")
        entities = self.ner.extract_entities(text)
        
        print("2. Extracting medical keywords...")
        keywords = self.ner.extract_keywords(text)
        
        print("3. Generating medical summary...")
        summary = self.summarizer.summarize_conversation(text)
        
        print("4. Analyzing patient sentiment...")
        patient_dialogue = self._extract_patient_dialogue(text)
        sentiment_results = []
        for dialogue in patient_dialogue[:3]:
            result = self.sentiment_analyzer.analyze_patient_dialogue(dialogue)
            sentiment_results.append({
                "dialogue": dialogue[:100] + "..." if len(dialogue) > 100 else dialogue,
                "analysis": result
            })
        
        print("5. Generating SOAP note...")
        soap_note = self.soap_generator.generate_soap_note(text)
        
        results = {
            "timestamp": datetime.now().isoformat(),
            "medical_summary": summary,
            "extracted_entities": entities,
            "keywords": keywords,
            "sentiment_analysis": sentiment_results,
            "soap_note": soap_note
        }
        
        print("\nPipeline completed successfully!")
        return results
    
    def _extract_patient_dialogue(self, text):
        lines = text.split('\n')
        patient_lines = []
        
        for line in lines:
            if line.strip().startswith('Patient:'):
                dialogue = line.replace('Patient:', '').strip()
                if dialogue:
                    patient_lines.append(dialogue)
        
        return patient_lines
    
    def export_results(self, results, output_path=None):
        if output_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = f"outputs/medical_nlp_results_{timestamp}.json"
        
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        print(f"\nResults saved to: {output_file}")
        return str(output_file)


def main():
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python -m src.pipeline <path_to_transcript>")
        sys.exit(1)
    
    transcript_path = sys.argv[1]
    
    with open(transcript_path, 'r', encoding='utf-8') as f:
        transcript = f.read()
    
    pipeline = MedicalNLPPipeline()
    results = pipeline.process_transcript(transcript)
    
    output_path = pipeline.export_results(results)
    
    print("\n" + "="*60)
    print("MEDICAL NLP PIPELINE RESULTS")
    print("="*60)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
