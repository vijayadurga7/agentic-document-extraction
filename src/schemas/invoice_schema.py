from pydantic import BaseModel, Field
from typing import Optional, List

# This is a blueprint for a single line item on an invoice.
class LineItem(BaseModel):
    description: str = Field(..., description="Description of the item or service.")
    quantity: int = Field(..., description="The quantity of the item.")
    unit_price: float = Field(..., description="The price of a single unit.")
    total: float = Field(..., description="The total price for this line item.")

# This is the main blueprint for an entire invoice.
class InvoiceExtraction(BaseModel):
    invoice_number: str = Field(..., description="The unique invoice number.")
    invoice_date: str = Field(..., description="The date the invoice was issued (e.g., 'YYYY-MM-DD').")
    due_date: Optional[str] = Field(None, description="The date payment is due.")
    # Change the line below to Optional[float]
    total_amount: Optional[float] = Field(None, description="The final total amount of the invoice.")
    line_items: List[LineItem] = Field(..., description="A list of all the items on the invoice.")
# This is the blueprint for the final JSON output of your agent.
class AgentOutput(BaseModel):
    doc_type: str
    fields: dict
    overall_confidence: float
    qa: dict