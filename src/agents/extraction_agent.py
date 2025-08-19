import os
import operator
import pytesseract
from typing import Annotated
from PIL import Image
from pdf2image import convert_from_path
from dotenv import load_dotenv
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_groq import ChatGroq
from langchain_core.pydantic_v1 import ValidationError
from langchain.prompts import ChatPromptTemplate
from langchain_core.pydantic_v1 import BaseModel, Field
from src.utils.validator_tools import check_line_item_sum, is_valid_date
# Load the API key from your .env file
load_dotenv()

# --- 1. Define the Agent's State ---
# This is like the agent's memory. It holds all the information as it goes through the steps.
class AgentState(TypedDict):
    document_path: str
    raw_text: str
    extraction_result: dict
    validation_results: dict
    confidence_scores: dict
    overall_confidence: float
    qa: Annotated[list, operator.add] 

# --- 2. Define the Pydantic Schemas (Blueprints) ---
# We'll use these to tell the AI what the output should look like.
# This is a simplified version for demonstration. You can use your detailed schemas later.
class InvoiceExtraction(BaseModel):
    invoice_number: str
    total_amount: float

# --- 3. Define the LLM (The Brain) ---
# This connects to the Groq API using your secret key.
llm = ChatGroq(model_name="llama-3.1-8b-instant")

# --- 4. Define the Nodes (The Steps) --- 
# This node extracts text from the image using OCR.
def perform_ocr_node(state: AgentState):
    print("-> Performing OCR...")
    file_path = state.get("document_path")
    if not file_path:
        raise ValueError("Document path is missing from the state.")
    
    file_extension = file_path.split('.')[-1].lower()
    full_text = ""
    
    if file_extension in ['png', 'jpg', 'jpeg']:
        try:
            full_text = pytesseract.image_to_string(Image.open(file_path))
            print("OCR from image complete.")
        except Exception as e:
            print(f"Error during image OCR: {e}")
            full_text = ""

    elif file_extension == 'pdf':
        try:
            # Convert PDF pages to images
            images = convert_from_path(file_path)
            for i, page_image in enumerate(images):
                page_text = pytesseract.image_to_string(page_image)
                full_text += f"\n--- Page {i+1} ---\n" + page_text
            print("OCR from PDF complete.")
        except Exception as e:
            print(f"Error during PDF OCR: {e}")
            full_text = ""
    else:
        print(f"Unsupported file type: {file_extension}")
    
    if not full_text:
        full_text = "No readable text found in document."
    print(f"--- OCR Output (Start) ---\n{full_text}\n--- OCR Output (End) ---")  
    return {"raw_text": full_text}

# This node uses the LLM to extract structured data from the text.
def extract_data_node(state: AgentState):
    print("-> Extracting data with Groq...")
    from langchain_core.prompts import ChatPromptTemplate
    from src.schemas.invoice_schema import InvoiceExtraction
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an expert at extracting structured data from documents. Extract the following fields from the text. If a field is not found, do not return a string like 'Not Found'; instead, return nothing."),
        ("user", "Text: {text}")
    ])
    
    structured_llm = llm.with_structured_output(InvoiceExtraction)
    extraction_chain = prompt | structured_llm
    
    try:
        extraction_result = extraction_chain.invoke({"text": state["raw_text"]})
        print("Extracted Data:", extraction_result.dict())
        return {"extraction_result": extraction_result.dict()}
    # Ensure this block returns a list.
    except Exception as e:
        print("Error during extraction:", e)
        # We must return a list for the 'qa' field.
        return {"extraction_result": {}, "qa": [{"failed_rules": ["Extraction failed"]}]}
# This node calculates confidence scores.
def calculate_confidence_node(state: AgentState):
    print("-> Calculating confidence score...")
    
    # Get the qa list safely, defaulting to an empty list
    qa_list = state.get("qa", [])
    
    # Check if the list is not empty before accessing its elements
    if qa_list:
        failed_rules = qa_list[0].get("failed_rules", [])
        notes = qa_list[0].get("notes", "")
    else:
        # Default to an empty list and note if there's no data
        failed_rules = []
        notes = ""
    
    if "Extraction failed" in failed_rules:
        overall_confidence = 0.1
        qa_note = {"notes": "Extraction failed, confidence is low."}
    elif failed_rules:
        # If there are other failed rules
        overall_confidence = 0.5
        qa_note = {"notes": "Some validation rules failed."}
    else:
        # If all rules passed
        overall_confidence = 0.95
        qa_note = {"notes": "All key fields passed validation."}
    
    return {"overall_confidence": overall_confidence, "qa": [qa_note]}
# This node validates the extracted data and updates the state.
def validate_data_node(state: AgentState):
    print("-> Validating extracted data...")
    extraction = state["extraction_result"]
    
    passed_rules = []
    failed_rules = []
    
    # Check if the extraction result is empty
    if not extraction or not extraction.get("invoice_number") or not extraction.get("total_amount"):
        failed_rules.append("Extraction failed: essential fields not found")
        qa_notes = {"passed_rules": passed_rules, "failed_rules": failed_rules}
        return {"qa": [qa_notes]}

    # Your original validation logic goes here, but it's now inside the 'if' block
    if check_line_item_sum(extraction.get("line_items", []), extraction.get("total_amount", 0)):
        passed_rules.append("totals_match")
    else:
        failed_rules.append("totals_match")
        
    qa_notes = {"passed_rules": passed_rules, "failed_rules": failed_rules}
    return {"qa": [qa_notes]}


# --- 5. Build the LangGraph Workflow ---
# This connects all the steps together into a complete process.
workflow = StateGraph(AgentState)

# Add the nodes
workflow.add_node("ocr", perform_ocr_node)
workflow.add_node("extract", extract_data_node)
workflow.add_node("validate", validate_data_node)
workflow.add_node("confidence", calculate_confidence_node)

# Set the entry point (where the process starts)
workflow.set_entry_point("ocr")

# Define the flow (the arrows between the steps)
workflow.add_edge("ocr", "extract")
workflow.add_edge("extract", "validate") 
workflow.add_edge("extract", "confidence")
workflow.add_edge("confidence", END)

# Compile the graph into a runnable agent
agent = workflow.compile()