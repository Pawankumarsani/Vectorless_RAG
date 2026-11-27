import json, os, time
from dotenv import load_dotenv
from pageindex import PageIndexClient
from groq import Groq

load_dotenv()
PAGEINDEX_KEY = os.getenv("PAGEINDEX_API_KEY")
GROQ_KEY = os.getenv("GROQ_API_KEY")

index_client = PageIndexClient(api_key=PAGEINDEX_KEY)
groq_client = Groq(api_key=GROQ_KEY)

PDF_PATH = "./India_Stock_Market_Annual_Report_FY2025-26.pdf"

print(f"Uploading PDF: {PDF_PATH}")
result = index_client.submit_document(PDF_PATH)
doc_id = result["doc_id"]

print("Uploaded!!")
print(f"Document ID: {doc_id}")
print("Save this ID u see it throughout the doc.")
#Document ID: pi-cmwxwfyb5003l0bnsdrc8z1rd

print("Building tree index...")
print("(This runs once per document - the index is cached for reuse)")

while True:
    status_result = index_client.agent_instructions(doc_id)
    status = status_result.get("status")
    print(f"Status: {status}")
    
    if status == "completed":
        print("\n Tree index ready!")
        break
    elif status == "failed":
        print("\n Processing failed. Check your PDF format.")
        break
    
    time.sleep(5)
    
tree_result = index_client.get_tree(doc_id, node_summary=True)
pageindextree = tree_result.get("result", [])

print(f"Top-level sections: {len(pageindextree)}")
print("\n Raw tree (first node):")
print(json.dumps(pageindextree[0] if pageindextree else {}, indent=2))

