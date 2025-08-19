import streamlit as st
from PIL import Image
from src.agents.extraction_agent import agent
import io
import os
import tempfile

# Set up the title of your app
st.title("Agentic Document Extraction")
st.write("Upload a document (PDF or image) to extract key information.")

# Create a file uploader button
uploaded_file = st.file_uploader("Choose a document", type=["jpg", "jpeg", "png", "pdf"])

if uploaded_file is not None:
    # Save the uploaded file to a temporary location
    with tempfile.NamedTemporaryFile(delete=False, suffix=f".{uploaded_file.name.split('.')[-1]}") as temp_file:
        temp_file.write(uploaded_file.read())
        temp_file_path = temp_file.name

    # Use a Streamlit spinner to show that the agent is working
    with st.spinner("Processing document..."):
        # The agent now gets the real file path
        result = agent.invoke({"document_path": temp_file_path})
        
        # Clean up the temporary file
        os.unlink(temp_file_path)

        # Show the results when the agent is done
        st.success("Extraction Complete!")
        
        st.subheader("Extracted Data")
        st.json(result.get("extraction_result", {}))
        
        st.subheader("Confidence Score")
        st.metric("Overall Confidence", f"{result.get('overall_confidence', 0):.2f}")

        st.subheader("QA and Validation Notes")
        with st.expander("Click to see details"):
            st.json(result.get("qa", {}))