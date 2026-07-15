import re
from collections import Counter

PROTECTED_BLOCK_PATTERN = re.compile(
    r"(\[TABLE \d+\].*?\[/TABLE \d+\]|\[FORMULA BLOCK \d+\].*?\[/FORMULA BLOCK \d+\])",
    re.DOTALL,
)

def normalize_whitespace(text):
    text = text.replace("\r\n", "\n").replace("\r","\n")
    text = re.sub(r"[ \t]+"," ",text)
    text = re.sub(r"\n{3,}","\n\n",text)
    return text.strip()

def fix_hyphenation(text):
    text = re.sub(r"([A-Za-z])-\s*\n\s*([A-Za-z])",r"\1-\2",text)
    return text

def  is_page_number_line(line):
    line = line.strip()

    if re.fullmatch(r"\d+",line):
        return True
    
    if re.fullmatch(r"Page\s+\d+(\s+of\s+\d+)?", line, flags=re.IGNORECASE):
        return True
    
    if re.fullmatch(r"-\s*\d+\s*-",line):
        return True
    
    return False

def looks_like_ocr_garbage(line):
    stripped = line.strip()

    if not stripped:
        return False
    if len(stripped) <= 2:
        return not re.fullmatch(r"[A-Za-z0-9]+", stripped)
    if re.fullmatch(r"[\W_]+",stripped):
        return True
    
    alpha_count = sum(char.isalpha() for char in stripped)
    digit_count = sum(char.isdigit() for char in stripped)
    visible_count = sum(not char.isspace() for char in stripped)

    if visible_count >=10 and alpha_count==0 and digit_count <=2 :
        return True
    repeated_noise = re.search(r"([^\w\s])\1{4,}",stripped)

    if repeated_noise :
        return True

    return False
    
def split_protected_blocks(text):
    parts = []
    last_index = 0

    for match in PROTECTED_BLOCK_PATTERN.finditer(text):
        if match.start() > last_index:
            parts.append(("normal",text[last_index:match.start()]))

        parts.append(("protected",match.group(0)))   
        last_index = match.end()

    if last_index < len(text):
        parts.append(("normal",text[last_index:]))  

    return parts
     
def clean_normal_text(text):
    text = fix_hyphenation(text)
    text = normalize_whitespace(text)

    cleaned_lines = []

    for line in text.splitlines():
        line = line.strip()

        if not line:
            cleaned_lines.append("")
            continue

        if is_page_number_line(line):
            continue

        if looks_like_ocr_garbage(line):
            continue

        cleaned_lines.append(line)

    return normalize_whitespace("\n".join(cleaned_lines))   


def clean_page_text(text):
    parts = split_protected_blocks(text)
    cleaned_parts = []

    for part_type , part_text in parts:
        if part_type == "protected":
            cleaned_parts.append(normalize_whitespace(part_text))
        else:
            cleaned_text = clean_normal_text(part_text)
            if cleaned_text:
                cleaned_parts.append(cleaned_text)    
    return normalize_whitespace("\n\n".join(cleaned_parts))

def get_top_bottom_lines(text,top_n=3, bottom_n=3):
    lines = [line.strip() for line in text.splitlines() if line.strip()]

    top_lines = lines[:top_n]

    bottom_lines = lines[-bottom_n:] if len(lines) > bottom_n else []
    return top_lines + bottom_lines

def find_repeated_headers_footers(documents,min_repetition=2):
    candidates = []

    for doc in documents:
        candidates.extend(set(get_top_bottom_lines(doc.get("text",""))))

    counts = Counter(candidates) 

    repeated = {
        line 
        for line,count in counts.items()
        if count >= min_repetition and len(line)<=120
    }  
    return repeated
def remove_repeated_headers_footers(text,repeated_lines):
    cleaned_lines = []
    for line in text.splitlines():
        stripped = line.strip()

        if stripped in repeated_lines:
            continue

        cleaned_lines.append(line)

    return normalize_whitespace("\n".join(cleaned_lines))   

def normalize_for_dedup(text):
    text = text.lower()
    text = re.sub(r"\s+"," ",text)
    text = re.sub(r"[^\w\s]","",text) 
    return text.strip()

def deduplicate_paragraphs(text,seen_paragraphs):
    paragraphs = re.split(r"\n\s*\n",text)
    unique_paragraphs = []

    for paragraph in paragraphs:
        paragraph = paragraph.strip()

        if not paragraph:
            continue
        key = normalize_for_dedup(paragraph)

        if len(key)> 40 and key in seen_paragraphs:
            continue
        if len(key) > 40 :
             seen_paragraphs.add(key)

        unique_paragraphs.append(paragraph)

    return normalize_whitespace("\n\n".join(unique_paragraphs))

def clean_document_pages(documents):
    repeated_lines = find_repeated_headers_footers(documents)
    seen_paragraphs = set()

    cleaned_documents = []

    for doc in documents:
        cleaned_text = doc.get("text","")

        cleaned_text = remove_repeated_headers_footers(
            cleaned_text,
            repeated_lines
        )  

        cleaned_text = clean_page_text(cleaned_text)

        cleaned_text =  deduplicate_paragraphs(
            cleaned_text,
            seen_paragraphs
        )     

        cleaned_doc = dict(doc)
        cleaned_doc["raw_text_length"] = len(doc.get("text",""))
        cleaned_doc["cleaned_text_length"] = len(cleaned_text)
        cleaned_doc['removed_repeated_line_count'] = len(repeated_lines)
        cleaned_doc["text"] = cleaned_text

        cleaned_documents.append(cleaned_doc)

    return cleaned_documents
