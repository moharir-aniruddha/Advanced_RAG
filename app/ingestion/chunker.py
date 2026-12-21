from langchain_text_splitters import RecursiveCharacterTextSplitter
from app.config import CHUNK_SIZE, CHUNK_OVERLAP

class DocumentChunker:


 @staticmethod
 def split_documents(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    chunks = splitter.split_documents(documents)

    # Prepend a context header so each chunk keeps its subject even once
    # splitting cuts it away from the sentence that actually names it (e.g.
    # a "He/His ..." paragraph deep in a biography never says the subject's
    # name). This is embedded and reranked along with the chunk -- not just
    # shown later -- since that's the stage where the context was lost.
    for chunk in chunks:
        source = chunk.metadata.get("source", "Unknown")
        page = chunk.metadata.get("page")
        if chunk.metadata.get("source_type") == "pdf" and page is not None:
            source = f"{source}, page {page}"
        chunk.page_content = f"Document: {source}\n\n{chunk.page_content}"

    return chunks

