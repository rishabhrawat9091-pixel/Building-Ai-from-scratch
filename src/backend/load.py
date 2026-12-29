
from pathlib import Path
from pypdf import PdfReader
from docx import Document


# --------------------------------
# 1. Load TXT files
# --------------------------------

def load_txt(path: Path) -> str:
    """
    Load text files with encoding fallback.
    """

    encodings = ["utf-8", "utf-8-sig", "cp1252", "latin-1"]

    for encoding in encodings:
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue

    raise ValueError(f"Unable to decode text file: {path}")


# --------------------------------
# 2. Load PDF files
# --------------------------------

def load_pdf(path: Path) -> str:
    """
    Extract text from PDF pages.
    """

    reader = PdfReader(str(path))

    pages = []

    for page in reader.pages:
        page_text = page.extract_text() or ""
        pages.append(page_text)

    return "\n".join(pages)


# --------------------------------
# 3. Load DOCX files
# --------------------------------

def load_docx(path: Path) -> str:
    """
    Extract text from Word documents.
    """

    document = Document(str(path))

    paragraphs = [
        paragraph.text
        for paragraph in document.paragraphs
        if paragraph.text.strip()
    ]

    return "\n".join(paragraphs)


# --------------------------------
# 4. Load individual document
# --------------------------------

def load_document(file_path: str) -> dict:
    """
    Load TXT, PDF or DOCX document.
    """

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    if not path.is_file():
        raise ValueError(f"Not a file: {path}")

    extension = path.suffix.lower()

    if extension == ".txt":
        text = load_txt(path)

    elif extension == ".pdf":
        text = load_pdf(path)

    elif extension == ".docx":
        text = load_docx(path)

    else:
        raise ValueError(
            f"Unsupported file format: {extension}"
        )

    if not text.strip():
        raise ValueError(
            f"No extractable text found in: {path}"
        )

    return {
        "text": text,
        "source": path.name,
        "file_path": str(path.resolve()),
        "file_type": extension
    }


# --------------------------------
# 5. Load all documents from folder
# --------------------------------

def load_documents(directory: str) -> list:
    """
    Load all supported documents recursively.
    """

    folder = Path(directory)

    if not folder.exists():
        raise FileNotFoundError(
            f"Directory not found: {folder}"
        )

    if not folder.is_dir():
        raise NotADirectoryError(
            f"Not a directory: {folder}"
        )

    documents = []

    supported_formats = {
        ".txt",
        ".pdf",
        ".docx"
    }

    for path in sorted(folder.rglob("*")):

        if (
            path.is_file()
            and path.suffix.lower() in supported_formats
        ):

            try:
                document = load_document(str(path))
                documents.append(document)

                print(f"Loaded: {path.name}")

            except Exception as error:
                print(f"Failed: {path.name} - {error}")

    return documents
