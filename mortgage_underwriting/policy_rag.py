"""RAG over the underwriting policy: section-aware chunking, ChromaDB vector store and policy retrieval."""

import os
import re
import uuid
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from typing import Dict, List
from . import config  # noqa: F401  (loads API keys and runtime setup)


# Policy sections are numbered ("1.2 Bankruptcy Discharge Requirements", "3.3 Large Deposit
# Requirements", ...). Splitting on those headings first means every chunk is a whole policy
# section with its section number attached, so retrieval returns complete rules and the
# grouping below can key on real metadata instead of guessing from the chunk text.
SECTION_SPLIT_PATTERN = r"(?m)^(?=\s*\d\.\d\s+[A-Z])"
SECTION_HEADING_PATTERN = r"^\s*(\d\.\d)\s+(.+)"


def split_policies_by_section(raw_text: str) -> List[Dict[str, str]]:
    """Split the policy text into numbered sections, each with its heading as metadata."""
    sections = []
    for block in re.split(SECTION_SPLIT_PATTERN, raw_text):
        block = block.strip()
        if not block:
            continue
        heading = re.match(SECTION_HEADING_PATTERN, block)
        label = f"{heading.group(1)} {heading.group(2).strip()}" if heading else "PREAMBLE"
        sections.append({"section": label, "text": block})
    return sections


# =================================================================
# =================================================================
# Complete create_policy_store() so it builds and returns a Chroma vector store indexed
# over the policy PDF. Steps:
#   1. Load the PDF with PyPDFLoader("underwriting_policies.pdf") and call .load().
#   2. Join every page's .page_content into one string with "\n".join(...).
#   3. Call split_policies_by_section(full_text) (given above) to get whole-section chunks.
#   4. For sections that are still too long, further split each section's text with
#      RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100).split_text(...).
#      Collect the resulting pieces into policy_chunks, and a matching list of
#      metadatas = [{"section": section["section"]}, ...] (one metadata dict per chunk).
#   5. Create embeddings = OpenAIEmbeddings(base_url=os.environ["OPENAI_API_BASE"]).
#   6. Build vectorstore = Chroma.from_texts(texts=policy_chunks, embedding=embeddings,
#      metadatas=metadatas, collection_name=f"underwriting_policies_{uuid.uuid4().hex[:8]}")
#      - the unique collection name means re-running this cell never appends to an old index.
#   7. Return vectorstore.
#    chunk's metadata always lines up with the chunk itself (same index in both lists).
# =============================================================================

# The course copy of the PDF carries a personal-use footer on every page (an e-mail address,
# a licence id and two notice lines). It is not policy, so it is removed before chunking:
# otherwise it lands in the middle of every section that runs across a page break, dilutes
# the embeddings, and puts an e-mail address into text that is later sent to the LLM.
PAGE_FOOTER_PATTERN = re.compile(
    r"(?m)^[ \t]*(?:"
    r"(?i:this file is meant for personal use by .*)"
    r"|(?i:sharing or publishing the contents in part or full is liable for legal action\.?)"
    r"|[\w.+-]+@[\w-]+(?:\.[\w-]+)+"                       # a line that is only an e-mail address
    r"|(?=[A-Z0-9]*\d)(?=[A-Z0-9]*[A-Z])[A-Z0-9]{10}"      # a line that is only the licence id
    r")[ \t]*\r?\n?"
)


def create_policy_store():
    """Create vector store with underwriting policies (loaded from PDF).

    Returns:
        ChromaDB vector store for policy retrieval
    """
    # 1. Load the policy manual, one Document per page.
    pages = PyPDFLoader("underwriting_policies.pdf").load()

    # 2. Join the pages into one string so a section that crosses a page break stays whole,
    #    drop the page footers, and turn the bullet glyph (which pypdf extracts as the control
    #    character \x7f) into a plain dash.
    full_text = "\n".join(page.page_content for page in pages)
    full_text = PAGE_FOOTER_PATTERN.sub("", full_text).replace("\x7f", "-")

    # 3. Split on the numbered headings: one block per policy section, with its label.
    sections = split_policies_by_section(full_text)

    # 4. Only sections that are still too long are split further. Every piece keeps the
    #    section label of its parent, and the two lists are built together so the metadata
    #    at index i always belongs to the chunk at index i.
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    policy_chunks: List[str] = []
    metadatas: List[Dict[str, str]] = []
    for section in sections:
        for piece in splitter.split_text(section["text"]):
            policy_chunks.append(piece)
            metadatas.append({"section": section["section"]})

    # 5. Embeddings through the same OpenAI-compatible endpoint as the chat model.
    embeddings = OpenAIEmbeddings(base_url=os.environ["OPENAI_API_BASE"])

    # 6. A unique collection name, so re-running this cell never appends to an old index.
    vectorstore = Chroma.from_texts(
        texts=policy_chunks,
        embedding=embeddings,
        metadatas=metadatas,
        collection_name=f"underwriting_policies_{uuid.uuid4().hex[:8]}",
    )

    print(f"📚 Indexed {len(policy_chunks)} chunks from {len(sections)} policy sections "
          f"({len(pages)} PDF pages)")

    # 7. Hand the store back to the caller.
    return vectorstore


# =================================================================
# =================================================================
# Complete retrieve_relevant_policies(query, vectorstore) -> str. Steps:
#   1. docs = vectorstore.similarity_search(query, k=6)
#   2. Group the results by their "section" metadata (doc.metadata.get("section", "OTHER")):
#      build a dict mapping section -> combined text, so if two chunks share a section you
#      append the new text rather than overwriting (and don't duplicate identical text).
#   3. Return everything joined as:
#        "[Policy <section>]\n<text>"   for each section, separated by a blank line.
#      (This exact "[Policy ...]" format is what the direct-test cell below checks for.)
#    is the section label you stored as metadata when you built the store above.
# =============================================================================

def retrieve_relevant_policies(query: str, vectorstore) -> str:
    """Retrieve the most relevant policy text, grouped by its policy section number."""
    # 1. The six chunks closest to the query.
    docs = vectorstore.similarity_search(query, k=6)

    # 2. Group by section. A dict keeps first-seen order, so the best-matching section leads.
    #    Two chunks of one section are appended under the same label; identical text is skipped.
    grouped: Dict[str, List[str]] = {}
    for doc in docs:
        section = doc.metadata.get("section", "OTHER")
        text = doc.page_content.strip()
        pieces = grouped.setdefault(section, [])
        if text and text not in pieces:
            pieces.append(text)

    # 3. "[Policy <section>]" label, then the text, with a blank line between sections.
    return "\n\n".join(
        f"[Policy {section}]\n" + "\n".join(pieces)
        for section, pieces in grouped.items() if pieces
    )


# System initialization
vectorstore = create_policy_store()

print("✅ RAG policy system created!")
print("\n📖 Policy coverage:")
print("  - Credit guidelines")
print("  - Income verification rules")
print("  - Asset requirements")
print("  - Collateral standards")
