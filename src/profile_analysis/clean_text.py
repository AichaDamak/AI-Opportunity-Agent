
import re

def clean_text(text):
    cleaned_text = re.sub(r' +', ' ', text)
    cleaned_text = re.sub(r'\n+', '\n', cleaned_text)
    cleaned_text = re.sub(r' *\n *', '\n', cleaned_text)
    cleaned_text = cleaned_text.strip()

    return cleaned_text
