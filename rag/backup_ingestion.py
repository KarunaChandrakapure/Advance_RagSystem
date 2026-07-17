import pdfplumber
import re
import fitz
import tempfile
import hashlib
from pathlib import Path
from paddleocr import PaddleOCR
from rag.config import (
   OCR_DEVICE,
   OCR_DPI,
   OCR_ENABLED,
   OCR_MAX_PAGES_PER_DOCUMENT,
   OCR_MIN_TEXT_CHARS,
)
from rag.logging_config import logger
from rag.text_cleaning import clean_document_pages


_paddle_ocr = None
def resolve_pdf_paths(input_paths):
   pdf_paths = []
   for input_path in input_paths:
      path = Path(input_path)
      if path.is_file() and path.suffix.lower()==".pdf":
         pdf_paths.append(path)
      elif path.is_dir():
         pdf_paths.extend(sorted(path.glob("*.pdf")))  

   return sorted(set(pdf_paths))      

def calculate_file_hash(file_path):
   sha256 = hashlib.sha256()
   with open(file_path,"rb") as file:
      for block in iter(lambda: file.read(1024*1024),b""):
         sha256.update(block)
   return sha256.hexdigest()

def create_document_id(file_path,file_hash):
   return f"{Path(file_path).stem}-{file_hash[:12]}"   
   


def clean_text(text):
    text = text.replace("<EOS>"," ")
    text = text.replace("<pad>"," ")

    #keep hyphentaed words together : position-\nwise -> position-wise
    text = re.sub(r"-\s*\n\s*", "-",text)

    #Normaize spaces but preserve newlines 
    text = re.sub(r"[ \t]+"," ",text)

    #Reduce too many blank lines
    text = re.sub(r"\n{3,}","\n\n",text)
   
    return text.strip()

# Add formula-like line detector
def is_formula_like(line):
   line = line.strip()
   if not line:
      return False
   if len(line) > 160:
      return False
   word_count = len(re.findall(r"[A-Za-z]{3,}",line))
   if word_count > 8:
      return False
   math_symbols = set("=+-*/^()[]{}<>|")
   symbol_count = sum(1 for char in line if char in math_symbols)
   digit_count = sum(1 for char in line if char.isdigit())
   has_equals = "=" in line
   has_operator = any(op in line for op in ["+", "-", "*", "/", "^", "<", ">"])
   has_variable = bool(re.search(r"\b[A-Za-z][A-Za-z0-9]*\b",line))
   if has_equals and has_variable:
      return True
   if symbol_count and has_variable:
      return True
   if digit_count >=1 and symbol_count>=1 and has_variable:
      return True
   return False
   
   
    
#normalize_stacked_fractions(text):
def normalize_stack_fractions(text):
   return text
#    lines = text.splitlines()
#    normalized_lines = []
#    i = 0
#    while i <len(lines):
      
#       if i+2 < len(lines):
#         numerator=lines[i].strip()
#         middle = lines[i+1].strip()
#         denominator = lines[i+2].strip()

#         if ( "=" in middle and len(numerator)<80 and len(denominator) < 80 and is_formula_like(denominator)and is_formula_like(numerator)):
#            left_side = middle.replace("=","").strip()
#            normalized_lines.append(f"{left_side}={numerator}/{denominator}")
#            i +=3
#            continue
#       normalized_lines.append(lines[i])    
#       i +=1
#    return "\n".join(normalized_lines)   
        
#Block Extractor
def extract_formula_blocks(text):
   lines =text.splitlines()
   formula_blocks = []
   current_block = []

   for line in lines:
      stripped=line.strip()
      if not stripped:
        if current_block:
            formula_blocks.append(current_block)
            current_block = []
        continue
      if is_formula_like(stripped):
        current_block.append(stripped)  
      else:
         if current_block :
            formula_blocks.append(current_block) 
            current_block = []

   if current_block:
      formula_blocks.append(current_block)

   formula_texts = []
   for block_number , block in enumerate(formula_blocks,start=1):
      formula_texts.append(
         f"[FORMULA BLOCK {block_number}]\n"+
         "\n".join(block) +
         f"\n[/FORMULA BLOCK {block_number}]"
      )  
   return "\n\n".join(formula_texts)  



# Add Table Extractor 
def extract_tables_from_page(page):
   table_blocks = []
   for table_number , table in enumerate(page.extract_tables() or [], start=1):
      rows = []
      for row in table:
         clean_row = [cell.strip() if cell else "" for cell in row]
         rows.append(" | ".join(clean_row))

      table_blocks.append(
         f"[TABLE {table_number}]\n"+
         "\n".join(rows)+
         f"\n[/TABLE {table_number}]"
      )     
   return "\n\n".join(table_blocks)
               

# Add Image/Graph Detector
def detect_visual_content(pdf_path,page_index):
   notes = []
   doc = fitz.open(str(pdf_path))
   page = doc[page_index]    
   image_count = len(page.get_images(full=True)) 
   drawing_count = len(page.get_drawings())

   if image_count:
      notes.append(f"[IMAGE CONTENT] Page contains {image_count} image(s).") 

   if drawing_count:
      notes.append(f"[GRAPHS OR DIAGRAM CONTENT] Page contains {drawing_count} vector during drawing objects(s) possibly charts,plots,diagrams, or formula graphics")
   doc.close()

   return "\n".join(notes)   

          
def get_paddle_ocr():
   global _paddle_ocr
   if _paddle_ocr is None:
    _paddle_ocr = PaddleOCR(
    lang="en",
    use_doc_orientation_classify=True,
    use_doc_unwarping=False,
    use_textline_orientation=True,
    device=OCR_DEVICE,
)
   return _paddle_ocr

def get_box_position(box):
   box = box.tolist() if hasattr(box,"tolist") else box
   if len(box)==4 and all(isinstance(value,(int,float)) for value in box):
      return float(box[0]),float(box[1])
   xs=[float(point[0]) for point in box]
   ys =[float(point[1])for point in box]
   return min(xs) , min(ys)

def extract_text_from_paddle_results(result,min_score=0.45):
   lines = []
   confidence_scores = []
   for res in result:
      data = getattr(res,"json",res)
      if callable(data):
         data = data()
      if isinstance(data,dict):
         data = data.get("res",data)  

      texts = data.get("rec_texts",[]) if isinstance(data,dict)  else []
      scores = data.get("rec_scores",[]) if isinstance(data,dict)  else []
      boxes = data.get("rec_boxes",[]) if isinstance(data,dict) else []
      items = []

      for index , text in enumerate(texts):
         text = str(text).strip()
         if not text:
            continue
         score = float(scores[index]) if index < len(scores) else 1.0
         if score < min_score:
            continue
         if index < len(boxes):
            x,y = get_box_position(boxes[index])
         else:
            x,y = 0,index
         items.append((int(y//10),x,text,score))  
      for _,_,text,score in sorted(items):
         lines.append(text)
         confidence_scores.append(score)

   avg_confidence = (
      sum(confidence_scores)/len(confidence_scores)
      if confidence_scores
      else None
   )      

   return {
           "text": "\n".join(lines) ,
           "ocr_confidence" : avg_confidence,
           "ocr_line_count" : len(lines)
   }
            

def ocr_pdf_page_with_paddle(pdf_path,page_index,dpi=OCR_DPI):
   scale = dpi/72
   doc = fitz.open(str(pdf_path))

   try :
      page = doc[page_index]
      pix = page.get_pixmap(matrix=fitz.Matrix(scale,scale),alpha=False)
      with tempfile.NamedTemporaryFile(suffix=".png",delete=False) as temp_file:
         image_path = temp_file.name

      try :
         pix.save(image_path)   
         result = get_paddle_ocr().predict(image_path)
         return extract_text_from_paddle_results(result)
      finally:
         Path(image_path).unlink(missing_ok=True)

 
   finally:
      doc.close()

def get_visual_metadata(pdf_path,page_index):
   doc = fitz.open(str(pdf_path))
   try :
      page = doc[page_index]
      return {
      "image_count" : len(page.get_images(full=True)),
      "drawing_count" : len(page.get_drawings()),
   }   
   finally :
      doc.close()

def read_documents_from_paths(input_paths):
   all_documents = []
   pdf_paths = resolve_pdf_paths(input_paths)
   for pdf_path in pdf_paths:
      all_documents.extend(read_text_from_pdf(pdf_path))
   return all_documents

def read_text_from_pdf(pdf_path):
   pdf_path = Path(pdf_path)
   file_hash = calculate_file_hash(pdf_path)
   document_id = create_document_id(pdf_path,file_hash)
   documents = []
   ocr_attempted_pages = 0

   with pdfplumber.open(str(pdf_path)) as pdf:
      total_pages = len(pdf.pages)

      for page_number , page in enumerate(pdf.pages,start=1):
         page_text = page.extract_text(layout=True) or ""
         cleaned_page_text = clean_text(page_text)

         visual_metadata = get_visual_metadata(pdf_path,page_number-1)
         image_count = visual_metadata.get("image_count",0)
         drawing_count = visual_metadata.get("drawing_count",0)

         has_visual_content = image_count > 0 or drawing_count > 0
         has_enough_text = len(cleaned_page_text) >= OCR_MIN_TEXT_CHARS

         if has_enough_text and has_visual_content:
            page_type = "mixed_text_visual"
         elif has_enough_text:
            page_type = "text_pdf"
         elif has_visual_content:
            page_type = "scanned_or_visual_pdf"
         else:
            page_type = "low_text_pdf"

         ocr_result = {
            "text": "",
            "ocr_confidence": None,
            "ocr_line_count": 0,
            "ocr_error": None,
         }
         extraction_method = "pdf_text"
         ocr_used = False
         ocr_needed = not has_enough_text
         ocr_attempted = False
         ocr_skipped_reason = None

         if ocr_needed:
            if not OCR_ENABLED:
               ocr_skipped_reason = "ocr_disabled"
            elif ocr_attempted_pages >= OCR_MAX_PAGES_PER_DOCUMENT:
               ocr_skipped_reason = "ocr_page_budget_exceeded"
            else:
               ocr_attempted = True
               ocr_used = True
               ocr_attempted_pages += 1

         if ocr_attempted:
            try:
               ocr_result = ocr_pdf_page_with_paddle(pdf_path,page_number-1)
               ocr_result["ocr_error"] = None
            except Exception as error:
               logger.exception(
                  "OCR failed for %s page %s; continuing with available PDF text",
                  pdf_path,
                  page_number,
               )
               ocr_result = {
                  "text": "",
                  "ocr_confidence": None,
                  "ocr_line_count": 0,
                  "ocr_error": str(error),
               }

            if ocr_result.get("text","").strip():
               extraction_method = "paddle_ocr"
            else:
               extraction_method = "pdf_text_low_content"
         elif ocr_needed:
            extraction_method = "pdf_text_low_content"

         ocr_text = ocr_result.get("text","")
         primary_text = ocr_text if ocr_text.strip() else page_text

         formula_blocks = extract_formula_blocks(primary_text)
         table_text = extract_tables_from_page(page)
         visual_notes = detect_visual_content(pdf_path,page_number-1)
         table_count = table_text.count("[TABLE ")

         combined_text = "\n\n".join(
            part for part in [
               primary_text,
               formula_blocks,
               table_text,
               visual_notes
            ]
            if part and part.strip()
         )
         combined_text = clean_text(combined_text)

         documents.append(
            {
               "document_id" : document_id,
               "file_hash":file_hash,
               "file_name":pdf_path.name,
               "source":str(pdf_path),

               "page":page_number,
               "total_pages":total_pages,
               "text": combined_text,

               "page_type": page_type,
               "extraction_method":extraction_method,

               "pdf_text_chars" : len(cleaned_page_text),
               "ocr_needed" : ocr_needed,
               "ocr_used" : ocr_used,
               "ocr_attempted" : ocr_attempted,
               "ocr_skipped_reason" : ocr_skipped_reason,
               "ocr_text_chars" : len(ocr_text),
               "ocr_confidence" : ocr_result.get("ocr_confidence"),
               "ocr_line_count" : ocr_result.get("ocr_line_count",0),
               "ocr_error" : ocr_result.get("ocr_error"),

               "table_count" : table_count,
               "table_text":table_text,

               "image_count":image_count,
               "drawing_count":drawing_count,
               "visual_notes":visual_notes
            }
         )

   return clean_document_pages(documents)
        


