import sys
from pathlib import Path

from src.pipeline import MedicalNLPPipeline


def main():
    if len(sys.argv) < 2:
        print("Usage: python main.py <path_to_transcript_file>")
        print("\nExample:")
        print("  python main.py data/sample_conversation.txt")
        sys.exit(1)
    
    transcript_path = sys.argv[1]
    
    if not Path(transcript_path).exists():
        print(f"Error: File not found - {transcript_path}")
        sys.exit(1)
    
    print(f"Processing: {transcript_path}")
    
    with open(transcript_path, 'r') as f:
        text = f.read()
    
    pipeline = MedicalNLPPipeline()
    results = pipeline.process_transcript(text)
    
    output_file = pipeline.export_results(results)
    
    print(f"\nDone! Check {output_file} for results.")


if __name__ == "__main__":
    main()
