import nest_asyncio
import chromadb
import os
import json
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.huggingface import HuggingFaceLLM
from llama_index.core.prompts import PromptTemplate
import fitz
from gtts import gTTS
import re
from PIL import Image, ImageFilter
import pytesseract
from fuzzywuzzy import process
import uuid
from datetime import datetime
from fastapi import FastAPI, UploadFile, File, HTTPException
from dotenv import load_dotenv
from pydantic import BaseModel
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import base64
import logging
import torch
from transformers import BitsAndBytesConfig

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

# Initialize ChromaDB client
chroma_client = chromadb.PersistentClient(path="./chroma_db")

# Define directories
OUTPUT_DIR = "outputs"
IMAGE_DIR = os.path.join(OUTPUT_DIR, "images")
AUDIO_DIR = os.path.join(OUTPUT_DIR, "audio")
UPLOAD_DIR = "Uploads"
os.makedirs(IMAGE_DIR, exist_ok=True)
os.makedirs(AUDIO_DIR, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)

# In-memory cache for query results
QUERY_CACHE = {}

# Metadata and JSON files
METADATA_FILE = "pdf_metadata.json"
JSON_FILE = "query_responses_4.json"

# Pydantic model for query input
class QueryInput(BaseModel):
    query: str

# Initialize JSON file
def init_json_file():
    if not os.path.exists(JSON_FILE):
        with open(JSON_FILE, 'w') as f:
            json.dump({}, f)
    migrate_json_file()

# Migrate old JSON entries to new format
def migrate_json_file():
    try:
        with open(JSON_FILE, 'r+') as f:
            data = json.load(f)
            updated = False
            for query_id, entry in data.items():
                if isinstance(entry, dict):
                    if "page_number" in entry and "page_numbers" not in entry:
                        entry["page_numbers"] = [entry["page_number"]] if entry["page_number"] else []
                        del entry["page_number"]
                        updated = True
                    if "image_path" in entry and "image_paths" not in entry:
                        entry["image_paths"] = [entry["image_path"]] if entry["image_path"] and entry["image_path"] != "http://127.0.0.1:8080/outputs/images/None" else []
                        del entry["image_path"]
                        updated = True
            if updated:
                f.seek(0)
                json.dump(data, f, indent=4)
                f.truncate()
                logger.info("Migrated JSON file to new format with page_numbers and image_paths.")
    except Exception as e:
        logger.error(f"Error migrating JSON file: {e}")

# Initialize metadata file
def init_metadata_file():
    if not os.path.exists(METADATA_FILE):
        with open(METADATA_FILE, 'w') as f:
            json.dump({}, f)

# Load PDF metadata
def load_pdf_metadata():
    init_metadata_file()
    try:
        with open(METADATA_FILE, 'r') as f:
            return json.load(f)
    except Exception as e:
        logger.error(f"Error loading PDF metadata: {e}")
        return {}

# Parse supplier data from text with round information
def parse_supplier_data(text, file_name):
    supplier_name = file_name.split('.')[0].replace('-', ' ').title()
    round_match = re.search(r'Round (\d+)', text, re.IGNORECASE)
    round_number = round_match.group(1) if round_match else "Unknown"
    total_budget = 0
    materials = {}
    delivery_initial = None
    delivery_final = None
    clients = []
    rating = None

    lines = text.split("\n")
    cost_pattern = r'([a-zA-Z\s]+?)\s+(\d+\s+\w+)\s+([\d,]+)\s+\d+\s*\\?×\s*[\d,]+\s+([\d,]+)'
    total_pattern = r'(?:Grand Total|Total Cost)\s+([\d,]+)'
    delivery_initial_pattern = r'(?:Initial|Start Date):\s*(\d{1,2}\s+[A-Za-z]+\s+\d{4})'
    delivery_final_pattern = r'(?:Final Handover|End Date):\s*(\d{1,2}\s+[A-Za-z]+\s+\d{4})'
    clients_pattern = r'^\s*([A-Za-z\s]+)$'
    rating_pattern = r'(\d\.\d)\s*/\s*5\s*—'

    for line in lines:
        line = line.strip()
        if not line:
            continue
        cost_match = re.search(cost_pattern, line, re.IGNORECASE)
        if cost_match:
            try:
                material = cost_match.group(1).strip()
                quantity = cost_match.group(2).strip()
                unit_price = int(cost_match.group(3).replace(",", ""))
                total_price = int(cost_match.group(4).replace(",", ""))
                materials[material] = {"Quantity": quantity, "Unit Price": unit_price, "Total Price": total_price}
            except ValueError as e:
                logger.warning(f"Skipping malformed cost entry in {file_name}: {line} ({e})")
                continue
        
        total_match = re.search(total_pattern, line, re.IGNORECASE)
        if total_match:
            try:
                total_budget = int(total_match.group(1).replace(",", ""))
            except ValueError as e:
                logger.warning(f"Invalid total budget in {file_name}: {line} ({e})")
        
        delivery_initial_match = re.search(delivery_initial_pattern, line, re.IGNORECASE)
        if delivery_initial_match:
            try:
                delivery_initial = datetime.strptime(delivery_initial_match.group(1), "%d %B %Y")
            except:
                delivery_initial = None
        
        delivery_final_match = re.search(delivery_final_pattern, line, re.IGNORECASE)
        if delivery_final_match:
            try:
                delivery_final = datetime.strptime(delivery_final_match.group(1), "%d %B %Y")
            except:
                delivery_final = None
        
        clients_match = re.search(clients_pattern, line, re.IGNORECASE)
        if clients_match and clients_match.group(1).strip() in [
            "Grand Developments Ltd.", "Eco Builds Co.", "Prestige Infrastructures", "Urban Foundations",
            "Grand Structures Ltd.", "Urban Projects Co.", "Elite Developments", "Modern Builds",
            "Green Structures Ltd.", "Sustainable Builds", "Eco Designs Co.", "Urban Eco Projects"
        ]:
            clients.append(clients_match.group(1).strip())
        
        rating_match = re.search(rating_pattern, line, re.IGNORECASE)
        if rating_match:
            rating = float(rating_match.group(1))

    structured_data = {
        "Supplier": supplier_name,
        "Round": round_number,
        "Materials": materials,
        "Total Budget": total_budget if total_budget > 0 else "Not specified",
        "File": file_name,
        "Delivery Initial": delivery_initial,
        "Delivery Final": delivery_final,
        "Clients": clients,
        "Rating": rating
    }
    logger.info(f"Parsed supplier data for {file_name}: {json.dumps(structured_data, default=str)[:500]}")
    return structured_data

# Index uploaded PDF
def index_pdf(pdf_path, embed_model):
    try:
        collection_name = f"collection_{os.path.basename(pdf_path).replace('.pdf', '')}"
        chroma_client = chromadb.PersistentClient(path="./chroma_db")
        chroma_collection = chroma_client.get_or_create_collection(collection_name)
        vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
        documents = SimpleDirectoryReader(input_files=[pdf_path]).load_data()
        index = VectorStoreIndex.from_documents(documents, embed_model=embed_model)
        index.storage_context.persist(persist_dir="./chroma_db")
        metadata = load_pdf_metadata()
        metadata[pdf_path] = {"collection_name": collection_name}
        with open(METADATA_FILE, 'w') as f:
            json.dump(metadata, f, indent=4)
        logger.info(f"Indexed {pdf_path} into collection {collection_name}")
        return True
    except Exception as e:
        logger.error(f"Error indexing {pdf_path}: {e}")
        return False

# Load vector index for a PDF
def load_vector_index(file_path, embed_model):
    try:
        metadata = load_pdf_metadata()
        if file_path not in metadata:
            logger.warning(f"No index found for {file_path}. Upload again.")
            return None
        collection_name = metadata[file_path]["collection_name"]
        chroma_collection = chroma_client.get_or_create_collection(collection_name)
        logger.info(f"Collection {collection_name} has {chroma_collection.count()} documents.")
        vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
        vector_index = VectorStoreIndex.from_vector_store(vector_store, embed_model=embed_model)
        logger.info(f"Loaded vector index for {file_path} from collection {collection_name}.")
        return vector_index
    except Exception as e:
        logger.error(f"Error loading vector index for {file_path}: {e}")
        return None

# Enhanced prompt template for supplier data
qa_template = PromptTemplate(
    "You are an expert assistant analyzing construction supplier documents. Given the context, provide a concise, accurate, and relevant answer to the question. "
    "The context may include structured supplier data (e.g., materials, costs, delivery dates, ratings, clients, round number) or raw text from PDFs. "
    "For comparison queries, identify the best supplier based on total budget, rating, or delivery dates. "
    "If no relevant information is available, respond with 'No specific information found.' "
    "Context: {context_str}\nQuestion: {query_str}\nAnswer:"
)

# Format response and extract metadata
def format_response(response_text, file_path, query_text, structured_data=None):
    page_number = response_text['metadata'].get("page_number", "Unknown")
    query_lower = query_text.lower()
    response_str = response_text['text'].strip()

    if structured_data and any(keyword in query_lower for keyword in ["budget", "material", "delivery", "rating", "client", "compare", "comparison"]):
        if "budget" in query_lower:
            response_str = f"Total Budget for {structured_data['Supplier']} (Round {structured_data['Round']}): Rs {structured_data.get('Total Budget', 'Not specified')}"
        elif "material" in query_lower:
            materials = structured_data.get('Materials', {})
            response_str = f"Materials for {structured_data['Supplier']} (Round {structured_data['Round']}):\n" + \
                           "\n".join([f"{m}: Quantity={d['Quantity']}, Unit Price=Rs {d['Unit Price']}, Total=Rs {d['Total Price']}" for m, d in materials.items()])
        elif "delivery" in query_lower:
            initial = structured_data.get('Delivery Initial', 'Not specified')
            final = structured_data.get('Delivery Final', 'Not specified')
            response_str = f"Delivery for {structured_data['Supplier']} (Round {structured_data['Round']}): Initial: {initial}, Final: {final}"
        elif "rating" in query_lower:
            response_str = f"Rating for {structured_data['Supplier']} (Round {structured_data['Round']}): {structured_data.get('Rating', 'Not specified')}/5"
        elif "client" in query_lower:
            response_str = f"Clients for {structured_data['Supplier']} (Round {structured_data['Round']}): {', '.join(structured_data.get('Clients', ['Not specified']))}"
        elif "compare" in query_lower or "comparison" in query_lower:
            response_str = f"Comparison data for {structured_data['Supplier']} (Round {structured_data['Round']}): Total Budget: Rs {structured_data.get('Total Budget', 'Not specified')}, Rating: {structured_data.get('Rating', 'Not specified')}/5"

    if any(keyword in query_lower for keyword in ["who", "name"]):
        match = re.search(r'([A-Za-z\s]+)', response_str)
        name = match.group(0).strip() if match else "Not specified"
        return name, page_number
    elif any(keyword in query_lower for keyword in ["process", "steps", "flow"]):
        response_str = re.sub(r'^(.*?following steps:?)\s*\n*', '', response_str, flags=re.IGNORECASE | re.DOTALL).strip()
        steps = re.split(r'\n*(?:\d+\.\s*|\(\d+\)\s*|Step \d+:\s*|step \d+:\s*)', response_str, flags=re.IGNORECASE)
        steps = [step.strip() for step in steps if step.strip()]
        if steps:
            formatted_steps = [f"Step {i+1}: {step}" for i, step in enumerate(steps)]
            return "\n".join(formatted_steps), page_number
        return "No specific steps found in the provided context.", page_number
    return response_str, page_number

# Query a single PDF document
def query_document(vector_index, query_text, llm, file_path):
    try:
        doc = fitz.open(file_path)
        text = ""
        for page in doc:
            text += page.get_text("text") or ""
        structured_data = parse_supplier_data(text, os.path.basename(file_path))
        
        query_engine = vector_index.as_query_engine(
            llm=llm,
            response_mode="compact",
            similarity_top_k=30,
            text_qa_template=qa_template
        )
        response = query_engine.query(query_text)
        if not response.source_nodes:
            logger.warning(f"No matching document found in {file_path}.")
            return None, None, None, None
        metadata = response.source_nodes[0].metadata
        page_number = metadata.get("page_number")
        score = response.source_nodes[0].score if hasattr(response.source_nodes[0], 'score') else 0
        if not page_number:
            logger.warning(f"No page_number found in metadata for {file_path}.")
            return None, None, None, None
        logger.info(f"Retrieved context for {file_path} (page {page_number}, score {score}):\n{response.source_nodes[0].text[:500]}")
        metadata['context'] = response.source_nodes[0].text
        formatted_response, page_number = format_response(
            {"text": str(response), "metadata": metadata}, file_path, query_text, structured_data
        )
        formatted_response = re.sub(r'^(Based on the provided context,?\s*)', '', formatted_response, flags=re.IGNORECASE)
        if formatted_response:
            formatted_response = formatted_response[0].upper() + formatted_response[1:]
        return formatted_response, page_number, score, structured_data
    except Exception as e:
        logger.error(f"Error querying document {file_path}: {e}")
        return None, None, None, None

# Extract text from scanned PDFs (OCR)
def extract_text_from_image(pdf_path, page_number):
    try:
        doc = fitz.open(pdf_path)
        page = doc.load_page(page_number - 1)
        pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        img = img.convert("L")
        img = img.point(lambda x: 0 if x < 150 else 255, "1")
        img = img.filter(ImageFilter.SHARPEN)
        text = pytesseract.image_to_string(img, config='--psm 6')
        logger.info(f"OCR Extracted Text for {pdf_path} (page {page_number}):\n{text[:500]}")
        return text
    except Exception as e:
        logger.error(f"Error performing OCR on {pdf_path} (page {page_number}): {e}")
        return ""

# Convert image to base64
def image_to_base64(img_path):
    try:
        with open(img_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')
    except Exception as e:
        logger.error(f"Error converting image to base64: {e}")
        return None

# Extract images for relevant pages
def extract_images(file_path, page_numbers, query_id, image_dir):
    try:
        doc = fitz.open(file_path)
        image_paths = []
        for page_number in page_numbers:
            if not page_number:
                logger.warning(f"Invalid page number provided for {file_path}.")
                continue
            page = doc.load_page(page_number - 1)
            extracted_text = page.get_text("text")
            if not extracted_text.strip():
                logger.info(f"Page {page_number} has no extracted text. Trying OCR...")
                extracted_text = extract_text_from_image(file_path, page_number)
                if not extracted_text.strip():
                    logger.warning(f"OCR failed to extract text for {file_path} (page {page_number}).")
                    continue
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            img_path = os.path.join(image_dir, f"{query_id}_page_{page_number}.png")
            img.save(img_path)
            image_paths.append(f"http://127.0.0.1:8080/outputs/images/{os.path.basename(img_path)}")
            logger.info(f"Image saved as '{img_path}'")
        return image_paths
    except Exception as e:
        logger.error(f"Error extracting images for {file_path}: {e}")
        return []

# Generate audio response
def generate_audio(response_text, query_id, audio_dir):
    try:
        tts = gTTS(text=response_text, lang="en")
        audio_path = os.path.join(audio_dir, f"{query_id}_response.mp3")
        tts.save(audio_path)
        logger.info(f"Audio response saved as '{audio_path}'")
        return f"http://127.0.0.1:8080/outputs/audio/{os.path.basename(audio_path)}"
    except Exception as e:
        logger.error(f"Error generating audio: {e}")
        return None

# Save query and response to JSON
def save_to_json(query_id, query_text, response, page_numbers=None, image_paths=None, audio_path=None, pdf_path=None, structured_data=None):
    init_json_file()
    try:
        with open(JSON_FILE, 'r+') as f:
            data = json.load(f)
            data[query_id] = {
                "query": query_text,
                "response": response,
                "page_numbers": page_numbers or [],
                "image_paths": image_paths or [],
                "audio_path": audio_path,
                "pdf_path": f"http://127.0.0.1:8080/uploads/{os.path.basename(pdf_path)}" if pdf_path else None,
                "structured_data": structured_data,
                "timestamp": str(datetime.now())
            }
            f.seek(0)
            json.dump(data, f, indent=4)
            f.truncate()
        return data[query_id]
    except Exception as e:
        logger.error(f"Error saving to JSON: {e}")
        return {}

# Check cached query
def check_cached_query(query_text, max_age_hours=24):
    query_text_lower = query_text.lower()
    cache_key = query_text_lower
    if cache_key in QUERY_CACHE:
        logger.info(f"Returning in-memory cached response for query: {query_text}")
        cached = QUERY_CACHE[cache_key]
        return {
            "response": cached["response"],
            "page_numbers": cached.get("page_numbers", [cached.get("page_number")]) if cached.get("page_number") else [],
            "image_paths": cached.get("image_paths", [cached.get("image_path", "")]) if cached.get("image_path") else [],
            "audio_path": cached.get("audio_path"),
            "pdf_path": cached.get("pdf_path"),
            "structured_data": cached.get("structured_data"),
            "timestamp": datetime.now().isoformat()
        }
    init_json_file()
    try:
        with open(JSON_FILE, 'r') as f:
            data = json.load(f)
            for query_id, entry in data.items():
                if isinstance(entry, dict) and entry.get("query", "").lower() == query_text_lower:
                    timestamp = datetime.fromisoformat(entry["timestamp"])
                    age = (datetime.now() - timestamp).total_seconds() / 3600
                    if age < max_age_hours:
                        logger.info(f"Returning JSON-cached response for query: {query_text}")
                        page_numbers = entry.get("page_numbers", [entry.get("page_number")] if entry.get("page_number") else [])
                        image_paths = entry.get("image_paths", [entry.get("image_path", "")] if entry.get("image_path") and entry.get("image_path") != "http://127.0.0.1:8080/outputs/images/None" else [])
                        cached_response = {
                            "response": entry.get("response"),
                            "page_numbers": page_numbers,
                            "image_paths": image_paths,
                            "audio_path": entry.get("audio_path"),
                            "pdf_path": entry.get("pdf_path"),
                            "structured_data": entry.get("structured_data"),
                            "timestamp": datetime.now().isoformat()
                        }
                        QUERY_CACHE[cache_key] = cached_response
                        return cached_response
    except Exception as e:
        logger.error(f"Error checking cached query: {e}")
    return None

# Compare suppliers across rounds
def compare_suppliers(query_text, structured_data_list):
    query_lower = query_text.lower()
    if not any(keyword in query_lower for keyword in ["compare", "comparison"]):
        return None
    comparison = []
    for data in structured_data_list:
        supplier = data["Supplier"]
        round_number = data["Round"]
        total_budget = data.get("Total Budget", "Not specified")
        rating = data.get("Rating", "Not specified")
        comparison.append({
            "Supplier": supplier,
            "Round": round_number,
            "Total Budget": total_budget,
            "Rating": rating
        }) 
    if not comparison:
        return "No supplier data available for comparison."
    sorted_comparison = sorted(comparison, key=lambda x: x["Total Budget"] if isinstance(x["Total Budget"], int) else float('inf'))
    best_supplier = sorted_comparison[0] if sorted_comparison else None
    response = "Supplier Comparison:\n" + \
               "\n".join([f"{c['Supplier']} (Round {c['Round']}): Budget=Rs {c['Total Budget']}, Rating={c['Rating']}/5" for c in comparison]) + \
               (f"\nBest Supplier: {best_supplier['Supplier']} (Round {best_supplier['Round']}) with Budget=Rs {best_supplier['Total Budget']}" if best_supplier else "")
    return response

# Process queries with response ranking
def process_query(query_text, embed_model, llm, image_dir, audio_dir):
    cached_response = check_cached_query(query_text)
    if cached_response:
        return {
            "query": query_text,
            "response": cached_response["response"],
            "page_numbers": cached_response["page_numbers"],
            "image_paths": cached_response["image_paths"],
            "audio_path": cached_response["audio_path"],
            "pdf_path": cached_response["pdf_path"],
            "structured_data": cached_response["structured_data"],
            "timestamp": datetime.now().isoformat()
        }
    query_id = str(uuid.uuid4())
    metadata = load_pdf_metadata()
    pdf_files = list(metadata.keys())
    if not pdf_files:
        logger.warning("No indexed PDFs found. Upload PDFs.")
        json_save = save_to_json(query_id, query_text, "No indexed PDFs found.")
        return json_save
    responses = []
    structured_data_list = []
    for file_path in pdf_files:
        vector_index = load_vector_index(file_path, embed_model)
        if not vector_index:
            continue
        response, page_number, score, structured_data = query_document(vector_index, query_text, llm, file_path)
        if response and page_number and score is not None:
            responses.append({
                "response": response,
                "page_number": page_number,
                "score": score,
                "file_path": file_path,
                "structured_data": structured_data
            })
            structured_data_list.append(structured_data)
    if not responses:
        json_save = save_to_json(query_id, query_text, "No specific information found.")
        return json_save
    comparison_response = compare_suppliers(query_text, structured_data_list)
    if comparison_response:
        json_save = save_to_json(query_id, query_text, comparison_response, structured_data=structured_data_list)
        return json_save
    responses = sorted(responses, key=lambda x: x["score"], reverse=True)
    score_threshold = 0.7
    selected_responses = [r for r in responses if r["score"] >= score_threshold]
    if not selected_responses:
        selected_responses = [responses[0]]
    best_response = selected_responses[0]
    best_text_response = best_response["response"]
    file_page_map = {}
    for r in selected_responses:
        file_path = r["file_path"]
        if file_path not in file_page_map:
            file_page_map[file_path] = []
        file_page_map[file_path].append(r["page_number"])
    image_paths = []
    for file_path, page_numbers in file_page_map.items():
        image_paths.extend(extract_images(file_path, page_numbers, query_id, image_dir))
    best_file_path = best_response["file_path"]
    best_page_numbers = file_page_map.get(best_file_path, [best_response["page_number"]])
    logger.info(f"Best response from {best_file_path}, page {best_response['page_number']}, score {best_response['score']}")
    for r in responses[:3]:
        logger.info(f"Response from {r['file_path']}, page {r['page_number']}, score {r['score']}")
    audio_path = generate_audio(best_text_response, query_id, audio_dir)
    json_save = save_to_json(query_id, query_text, best_text_response, best_page_numbers, image_paths, audio_path, best_file_path, structured_data=best_response["structured_data"])
    cache_key = query_text.lower()
    QUERY_CACHE[cache_key] = {
        "response": best_text_response,
        "page_numbers": best_page_numbers,
        "image_paths": image_paths,
        "audio_path": audio_path,
        "pdf_path": f"http://127.0.0.1:8080/uploads/{os.path.basename(best_file_path)}" if best_file_path else None,
        "structured_data": best_response["structured_data"]
    }
    return json_save

# Main query processing method
def main_method(query_text):
    try:
        nest_asyncio.apply()
        embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True
        )
        llm = HuggingFaceLLM(
            model_name="meta-llama/Llama-3.1-8B-Instruct",
            tokenizer_name="meta-llama/Llama-3.1-8B-Instruct",
            device_map="auto",
            max_new_tokens=256,
            generate_kwargs={"temperature": 0.1, "top_p": 0.85, "do_sample": True},
            model_kwargs={"quantization_config": quantization_config}
        )
        response = process_query(query_text, embed_model, llm, IMAGE_DIR, AUDIO_DIR)
        return response
    except Exception as e:
        logger.error(f"Error in main_method: {e}")
        return {"error": f"Failed to process query: {str(e)}"}

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/outputs/images", StaticFiles(directory="outputs/images"), name="images")
app.mount("/outputs/audio", StaticFiles(directory="outputs/audio"), name="audio")
app.mount("/Uploads", StaticFiles(directory=UPLOAD_DIR), name="pdf")

@app.post("/query")
async def handle_query(input: QueryInput):
    try:
        response = main_method(input.query)
        if "steps:" in response['response'].lower():
            response['response'] = response['response'].replace("\n\n", "\n")
        return response
    except Exception as e:
        logger.error(f"Error handling query: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to handle query: {str(e)}")

@app.post("/upload")
async def upload_files(files: list[UploadFile] = File(...)):
    try:
        logger.info(f"Received upload request for files: {[file.filename for file in files]}")
        embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
        uploaded_files = []
        for file in files:
            if file.filename.endswith('.pdf'):
                file_path = os.path.join(UPLOAD_DIR, file.filename)
                with open(file_path, "wb") as f:
                    f.write(await file.read())
                if index_pdf(file_path, embed_model):
                    uploaded_files.append(file.filename)
                else:
                    logger.error(f"Failed to index {file.filename}")
            else:
                logger.warning(f"Skipped non-PDF file: {file.filename}")
        if uploaded_files:
            return {"message": f"Successfully uploaded and indexed: {', '.join(uploaded_files)}"}
        raise HTTPException(status_code=400, detail="No valid PDF files uploaded")
    except Exception as e:
        logger.error(f"Error uploading files: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to upload files: {str(e)}")

if __name__ == "__main__":
    try:
        import socket
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(('127.0.0.1', 8080)) == 0:
                logger.warning("Port 8080 is in use, trying port 8000")
                uvicorn.run(app, host="127.0.0.1", port=8000)
            else:
                uvicorn.run(app, host="127.0.0.1", port=8080)
    except Exception as e:
        logger.error(f"Failed to start server: {e}")
        raise
 
  
