"""
LibreChat Preprocessing Module
=============================
This module provides clean, modular loaders and normalizers for:
1. Persian PDF: 'data/justforfun_persian.pdf' (Just for Fun by Linus Torvalds, translated by Jadi)
2. Local HTML files: 'data/html/*.html' (Articles & pages from stallman.org)

Features:
- Character map replacement for XeLaTeX-encoded Persian glyphs (chr(876), chr(887), chr(890), chr(893), etc.)
- Persian text normalization (Arabic letters, ZWNJ, whitespace)
- BeautifulSoup HTML sanitization (stripping boilerplate, scripts, nav, footer)
- Rich metadata extraction (filename, title, source, doc_type)
- Detailed statistics and sample output verification
"""

import os
import re
from typing import List, Dict, Tuple, Optional
from bs4 import BeautifulSoup
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFium2Loader, PyMuPDFLoader


# ==============================================================================
# 1. Persian PDF Cleaning & Normalization
# ==============================================================================

# Mapping of non-standard Unicode glyphs found in justforfun_persian.pdf
GLYPH_REPLACEMENTS = {
    # Special combinations first
    chr(876) + ' ': 'ی ',
    chr(876) + '\r': 'ی ',
    chr(876) + '\n': 'ی\n',
    chr(876) + '\u200c': 'ی\u200c',
    
    # Individual character mappings
    chr(876): 'ی',   # ͬ (COMBINING LATIN SMALL LETTER R) -> ی
    chr(887): 'ک',   # ͷ (GREEK SMALL LETTER PAMPHYLIAN DIGAMMA) -> ک (پایانی/مستقل)
    chr(890): 'ک',   # ͺ (GREEK YPOGEGRAMMENI) -> ک (میانی/چسبان)
    chr(893): 'گ',   # ͽ (GREEK REVERSED DOTTED LUNATE SIGMA) -> گ
    chr(889): 'گ',   # \u0379 -> گ
    
    # Arabic to Persian standard letters
    'ي': 'ی',
    'ك': 'ک',
    'ة': 'ه',
    
    # Quotes and typographic punctuation
    '“': '"',
    '”': '"',
    '’': "'",
    '‘': "'",
    '‐': '-',
    '–': '-',
    '—': '-',
    '…': '...',
}


def normalize_persian_text(text: str) -> str:
    """
    Applies comprehensive Persian normalization:
    1. Replaces corrupt font glyphs from XeLaTeX digital PDF export.
    2. Converts Arabic kaf and yeh to standard Persian.
    3. Normalizes Persian prefix/suffix zero-width non-joiners (نیم‌فاصله).
    4. Cleans up excessive newlines, line numbers, and extra whitespaces.
    """
    if not text:
        return ""
    
    # 1. Replace corrupt font glyphs and Arabic forms
    for bad_char, good_char in GLYPH_REPLACEMENTS.items():
        text = text.replace(bad_char, good_char)
    
    # 2. Fix prefix 'می' and 'نمی' followed by space -> half space (ZWNJ \u200c)
    text = re.sub(r'\b(می|نمی)\s+', '\\1\u200c', text)
    
    # 3. Fix suffixes like 'ها', 'های', 'تر', 'ترین' preceded by space
    text = re.sub(r'\s+(ها|های|تر|ترین|ام|ات|اش|ایم|اید|اند)\b', '\u200c\\1', text)
    
    # 4. Remove standalone header/footer page numbers like 'صفحۀ ۱۲' or '30 \r\n'
    text = re.sub(r'^\s*\d+\s*$', '', text, flags=re.MULTILINE)
    text = re.sub(r'صفح[هۀ]\s*[\d\u06F0-\u06F9]+', '', text)
    
    # 5. Collapse multiple carriage returns and line feeds
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    text = re.sub(r'\n{3,}', '\n\n', text)
    
    # 6. Normalize multiple horizontal spaces
    text = re.sub(r'[ \t\f\v]+', ' ', text)
    
    return text.strip()


def load_and_clean_pdf(
    pdf_path: str,
    loader_type: str = "pypdfium2"
) -> List[Document]:
    """
    Loads justforfun_persian.pdf and applies normalization to each page.
    Returns a list of LangChain Document objects with enhanced metadata.
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF file not found at: {pdf_path}")
    
    if loader_type == "pypdfium2":
        loader = PyPDFium2Loader(pdf_path)
    elif loader_type == "pymupdf":
        loader = PyMuPDFLoader(pdf_path)
    else:
        raise ValueError(f"Unknown loader_type: {loader_type}")
    
    raw_docs = loader.load()
    cleaned_docs = []
    
    for idx, doc in enumerate(raw_docs):
        cleaned_content = normalize_persian_text(doc.page_content)
        
        # Skip empty pages
        if not cleaned_content:
            continue
            
        doc.page_content = cleaned_content
        doc.metadata.update({
            "source_type": "pdf_book",
            "title": "فقط برای تفریح (داستان یک انقلاب اتفاقی)",
            "author": "لینوس توروالدز و دیوید دیاموند (ترجمه جادی)",
            "page_number": idx + 1,
            "language": "fa"
        })
        cleaned_docs.append(doc)
        
    return cleaned_docs


# ==============================================================================
# 2. HTML Cleaning & Extraction (stallman.org)
# ==============================================================================

# Common non-English language extensions to optionally filter or flag
NON_ENGLISH_EXTS = ('.ru.html', '.fr.html', '.es.html', '.it.html', '.hy.html', '.eo.html', '.fa.html')

# Common boilerplate phrases found in stallman.org headers/nav
STALLMAN_BOILERPLATE_PATTERNS = [
    r"Richard Stallman's personal site\..*?What's bad about:.*?(?=\n\n|\.\s+[A-Z])",
    r"For current political commentary, see the daily political notes\.",
    r"RMS's Bio \| The GNU Project",
]


def clean_html_content(html_str: str) -> Tuple[str, str]:
    """
    Parses HTML content, strips useless tags, extracts title and clean text.
    Returns: (title, cleaned_text)
    """
    soup = BeautifulSoup(html_str, 'html.parser')
    
    # Extract page title
    title = "Stallman Article"
    if soup.title and soup.title.string:
        title = soup.title.string.strip()
    elif soup.find('h1'):
        title = soup.find('h1').get_text(strip=True)
    elif soup.find('h2'):
        title = soup.find('h2').get_text(strip=True)
        
    # Decompose script, style, navigation, header, footer, noscript
    for tag in soup(['script', 'style', 'nav', 'footer', 'header', 'noscript', 'aside', 'iframe']):
        tag.decompose()
        
    # Extract text with space separation
    text = soup.get_text(separator=' ', strip=True)
    
    # Strip common header boilerplate on stallman.org
    for pattern in STALLMAN_BOILERPLATE_PATTERNS:
        text = re.sub(pattern, '', text, flags=re.DOTALL | re.IGNORECASE)
        
    # Collapse multiple spaces and newlines
    text = re.sub(r'\s+', ' ', text).strip()
    return title, text


def load_and_clean_html_directory(
    html_dir: str,
    skip_non_english: bool = False,
    max_file_size_kb: Optional[int] = 300
) -> List[Document]:
    """
    Loads all HTML files from the given directory, cleans content using BeautifulSoup,
    and returns Document objects with rich metadata.
    
    Args:
        html_dir: Directory containing HTML files.
        skip_non_english: If True, skips translated files like .fr.html, .es.html.
        max_file_size_kb: If set, skips gigantic digest files like archives_polnotes.html
                          or slices them to avoid massive memory bloating.
    """
    if not os.path.exists(html_dir):
        raise FileNotFoundError(f"HTML directory not found: {html_dir}")
        
    html_files = [f for f in os.listdir(html_dir) if f.endswith('.html')]
    documents = []
    
    for filename in sorted(html_files):
        # Optional filter for translations
        if skip_non_english and filename.endswith(NON_ENGLISH_EXTS):
            continue
            
        filepath = os.path.join(html_dir, filename)
        file_size_kb = os.path.getsize(filepath) / 1024
        
        # Determine language tag from filename
        lang = "en"
        for ext in NON_ENGLISH_EXTS:
            if filename.endswith(ext):
                lang = ext.split('.')[1]
                break
                
        try:
            with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
        except Exception as e:
            print(f"Error reading {filename}: {e}")
            continue
            
        title, cleaned_text = clean_html_content(content)
        
        if not cleaned_text:
            continue
            
        # Handle exceptionally large files (like archives_polnotes.html ~617KB)
        is_large_file = file_size_kb > (max_file_size_kb or 999999)
        
        doc = Document(
            page_content=cleaned_text,
            metadata={
                "source_type": "html_page",
                "filename": filename,
                "title": title,
                "language": lang,
                "original_size_kb": round(file_size_kb, 1),
                "is_large_archive": is_large_file
            }
        )
        documents.append(doc)
        
    return documents


# ==============================================================================
# 3. Inspection & Statistics Runner
# ==============================================================================

def run_preprocessing_pipeline(
    pdf_path: str,
    html_dir: str
) -> Tuple[List[Document], List[Document]]:
    """
    Executes the entire loading, cleaning, and normalization pipeline.
    Prints detailed statistics and quality verification samples.
    """
    print("=" * 70)
    print("🚀 اجرای پایپلاین پیش‌پردازش داده‌های LibreChat")
    print("=" * 70)
    
    # 1. Processing Persian PDF
    print("\n[۱/۲] بارگذاری و پاکسازی فایل PDF (فقط برای تفریح)...")
    pdf_docs = load_and_clean_pdf(pdf_path, loader_type="pypdfium2")
    pdf_char_count = sum(len(d.page_content) for d in pdf_docs)
    
    print(f"✅ تعداد صفحات معتبر استخراج‌شده: {len(pdf_docs)} صفحه")
    print(f"✅ مجموع کاراکترهای متن پاکسازی‌شده PDF: {pdf_char_count:,} کاراکتر")
    
    # 2. Processing HTML files
    print("\n[۲/۲] بارگذاری و پاکسازی فایل‌های HTML (وب‌سایت استالمن)...")
    html_docs = load_and_clean_html_directory(html_dir, skip_non_english=False)
    html_char_count = sum(len(d.page_content) for d in html_docs)
    
    print(f"✅ تعداد فایل‌های HTML پردازش‌شده: {len(html_docs)} سند")
    print(f"✅ مجموع کاراکترهای استخراج‌شده HTML: {html_char_count:,} کاراکتر")
    
    # 3. Overall Statistics
    print("\n" + "=" * 70)
    print("📊 خلاصه آمار تجمیعی پیش‌پردازش:")
    print("=" * 70)
    print(f"• کل اسناد بارگذاری‌شده: {len(pdf_docs) + len(html_docs)} سند")
    print(f"• کل کاراکترهای آماده برای Chunking: {pdf_char_count + html_char_count:,} کاراکتر")
    
    # 4. Display quality samples
    print("\n" + "=" * 70)
    print("🔍 نمونه کیفیت متن پاکسازی‌شده PDF (صفحه ۱۵):")
    print("=" * 70)
    sample_pdf_page = next((d for d in pdf_docs if d.metadata.get('page_number') == 15), pdf_docs[0])
    print(sample_pdf_page.page_content[:450])
    print("\n" + "-" * 70)
    
    print("\n" + "=" * 70)
    print("🔍 نمونه کیفیت متن استخراج‌شده HTML (فایل skype.html):")
    print("=" * 70)
    sample_html = next((d for d in html_docs if d.metadata.get('filename') == 'skype.html'), html_docs[0])
    print(f"عنوان: {sample_html.metadata.get('title')}")
    print(f"متادیتا: {sample_html.metadata}")
    print(f"متن نمونه:\n{sample_html.page_content[:450]}...")
    print("=" * 70)
    
    return pdf_docs, html_docs


if __name__ == "__main__":
    base_dir = r"17_Final_Project_LibreChat/01_LibreChat_Implementation/librechat"
    pdf_file = os.path.join(base_dir, "data", "justforfun_persian.pdf")
    html_folder = os.path.join(base_dir, "data", "html")
    
    run_preprocessing_pipeline(pdf_file, html_folder)
