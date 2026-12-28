
import re

def clean_bible_file(input_file, output_file):
    with open(input_file, "r", encoding="utf-8") as f:
        text = f.read()

    # Remove verse numbers (e.g., 2:3, 12:25)
    text = re.sub(r'\b\d+:\d+\b ', '', text)

    # Collapse two or more consecutive newlines into one
    text = re.sub(r'\n{3,}', '\n\n', text)

    # Save cleaned text
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(text)


clean_bible_file("bible.txt", "bible_cleaned.txt")