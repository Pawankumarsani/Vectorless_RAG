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

print("Building tree index...")
print("(This runs once per document - the index is cached for reuse)")

while True:
    status_result = index_client.get_document(doc_id)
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

#-------------------------------Pretty-print the full tree------------------------------------
def print_tree(nodes, indent=0):
    """Recursively print tree titles for visual overview."""
    for node in nodes:
        prefix = "  " * indent + ("\u2514\u2500" if indent > 0 else "")
        page = node.get("page_index", "?")
        print(f"{prefix}[{node["node_id"]}] {node["title"]} (p.{page})")
        if node.get("node"):
            print_tree(node["nodes"], indent + 1)
            
print("Full Document Structure:\n")
print_tree(pageindextree)

# Count total Nodes
def count_nodes(nodes):
    total = len(nodes)
    for n in nodes:
        if n.get("nodes"):
            total += count_nodes(n["nodes"])
    return total
total = count_nodes(pageindextree)
print(f"Total Nodes in Tree: {total}")
print("Each node = one retrievable section of the document")

#-----------------------------------LLM Tree search Function-----------------------------------

def llm_tree_search(query: str, tree: list, model: str = "openai/gpt-oss-120b") -> dict:
    """_summary_

    Core PageIndex retrieval:
        Sends the query + document tree to an LLM.
        LLM reasons over the structure and returns relevant node_ids.

    Returns:
        dict with 'thinking' (reasoning) and 'node_list' (node IDs)
    """
    # Compress tree to save tokens — only send titles + short summaries
    def compress(nodes):
        out = []
        for n in nodes:
            entry = {
                "node_id": n["node_id"],
                "title": n["title"],
                "page": n.get("page_index", "?"),
                "summary": n.get("text", "")[:150]
            }
            if n.get("nodes"):
                entry["children"] = compress(n["nodes"])
            out.append(entry)
        return out
    
    compressed_tree = compress(tree)
    
    prompt = f"""You are given a query and a document's tree structure (like a Table of Contents).
Your task: identify which node IDs most likely contain the answer to the query.
Think step-by-step about which sections are relevant.

Query: {query}

Document Tree:
{json.dumps(compressed_tree, indent=2)}

Reply ONLY in this exact JSON format:
{{
    "thinking":"<your step-by-step reasoning>",
    "node_list": ["node_id1","node_id2"]
}}"""

    response = groq_client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content":prompt}],
        response_format={"type": "json_object"}
    )
    return json.loads(response.choices[0].message.content)

#----------------------------------Helper → Findes nodes by ID -----------------------------
def find_nodes_by_ids(tree: list, target_ids: list)->list:
    """Recursively walk the tree and collect nodes matching target_ids."""
    found=[]
    for node in tree:
        if node["node_id"] in target_ids:
            found.append(node)
        if node.get("nodes"):
            found.extend(find_nodes_by_ids(node["nodes"], target_ids))
    return found

#------------------------------Generate answer from retrieved nodes---------------------------
def generate_answer(query: str, nodes: list, model: str = "openai/gpt-oss-120b") -> str:
    """
    Takes retrieved nodes as context and generates a grounded answer.
    Instructs the LLM to cite section titles and page numbers.
    """
    if not nodes:
        return "!!!! No relevant sections found in the document."
    
    # Build context string from retrieved nodes
    context_parts = []
    for node in nodes:
        context_parts.append(
            f"[Section: '{node['title']}' | Page {node.get('page_index', '?')}]\n"
            f"{node.get('text', 'Content not available.')}"
        )
    context = "\n\n---\n\n".join(context_parts)
    
    prompt = f"""You are an expert document analyst.
Answer the question using ONLY the provided context.
For every claim you make, cite the section title and page number in parentheses.
Be concise and precise.

Question: {query}

Context:
{context}

Answer:"""
    
    response = groq_client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}]
    )
    
    return response.choices[0].message.content

#------------------------------------Vectorless RAG function--------------------------------
def vectorless_rag(query: str, tree: list, verbose: bool=True) -> str:
    """
    Full end-to-end PageIndex RAG pipeline:
    
    Step 1: LLM Tree Search  → finds relevant node_ids
    Step 2: Node Retrieval   → fetches section content
    Step 3: Answer Generation → produces cited answer
    """
    if verbose:
        print(f"{"="*100}")
        print(f"Query: {query}")
        print(f"{"="*100}")
        
    # Step 1: Tree Search
    search_result  = llm_tree_search(query, tree)
    node_ids       = search_result.get("node_list", [])
    
    if verbose:
        print(f"\n Reasoning: {search_result.get('thinking', '')[:200]}...")
        print(f" Retrieved node IDs: {node_ids}")
    
    # Step 2: Retrieve nodes
    nodes = find_nodes_by_ids(tree, node_ids)
    
    if verbose:
        print(f" Sections found: {[n['title'] for n in nodes]}")
    
    # Step 3: Generate answer
    answer = generate_answer(query, nodes)
    
    if verbose:
        print(f"\n Answer:\n{answer}")
    
    return answer

answer = vectorless_rag(
    query="The executive summary contradicts itself on the Nifty's closing level — which number is right?",
    tree=pageindextree
)

#-------------------------test with multiple queries---------------------------------
test_queries = [
    " If GDP grew 7.6%, why did the index fall 5.1% — and is the report's answer complete? ",
    "Of the ₹8.5 lakh crore domestic buying, how much was genuinely new household money?",
    "The 'best year ever' for IPOs came with the average issue down 17 percent from its offer price — is the primary market actually healthy?",
]

for q in test_queries:
    print()
    ans = vectorless_rag(q, pageindextree, verbose=False)
    print(f"Q: {q}")
    print(f"A: {ans[:300]}...")
    print("-" * 100)