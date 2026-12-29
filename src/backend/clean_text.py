import re
import ftfy
from bs4 import BeautifulSoup


def clean_text(text: str) -> str:

    # Fix encoding problems
    text = ftfy.fix_text(text)

    # Remove HTML tags
    text = BeautifulSoup(
        text, "html.parser"
    ).get_text(" ")

    # Normalize whitespace
    text = text.replace("\x00", " ")

    # Remove URLs
    text = re.sub(
        r"https?://\S+|www\.\S+",
        " ",
        text
    )

    # Remove excessive whitespace
    text = re.sub(r"[ \t]+", " ", text)

    # Normalize newlines
    text = re.sub(r"\n\s*\n+", "\n\n", text)

    return text.strip()