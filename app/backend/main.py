from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

from qdrant_client import QdrantClient
import qdrant_client.models as models
import litellm
from embedding_utils.embedders import litellmEmbedder, bm25Embedder, multimodalEmbedder
from pathlib import Path
import os
from dotenv import load_dotenv
load_dotenv()
app = FastAPI(title="Search Engine API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

client = QdrantClient(url="http://localhost:6333")

items_df_path = os.path.join(Path(os.getenv("DATA_PATH")), "5k_items_curated.csv")
queries_df_path = os.path.join(Path(os.getenv("DATA_PATH")), "queries_translated.csv")

embedder_options = {
    "dense": litellmEmbedder(items_df_path, queries_df_path, re_embed=False),
    "sparse": bm25Embedder(items_df_path, queries_df_path, re_embed=False),
    "image": multimodalEmbedder(items_df_path, queries_df_path, re_embed=False)
}

class SearchRequest(BaseModel):
    query: str
    translate_query: bool = False
    retrieval_type: str = "dense"
    db_name: str = "bm25_final_test"
    top_k: int = 5
    filter_vegan: Optional[bool] = None
    filter_lacFree: Optional[bool] = None
    filter_organic: Optional[bool] = None
    price_min: Optional[float] = None
    price_max: Optional[float] = None

class SearchResult(BaseModel):
    id: str
    score: float
    text_field: str
    vegan: bool
    lacFree: bool
    organic: bool
    price: float
    image_url: Optional[str] = None

class SearchResponse(BaseModel):
    query: str
    results: List[SearchResult]
    total_results: int

@app.get("/")
def read_root():
    return {"message": "Search Engine API"}

@app.get("/config")
def get_config():
    return {
        "retrieval_types": list(embedder_options.keys()),
        "default_db_name": "bm25_final_test",
        "max_top_k": 20
    }

@app.post("/search", response_model=SearchResponse)
def search(request: SearchRequest):
    try:
        print(f"Received search request: {request}")  # Debug log
        query = request.query
        
        if request.translate_query:
            response = litellm.completion(
                model="gpt-4.1-mini",
                messages=[
                    {"role": "system", "content": "You are a translation assistant that translates Brazilian Portuguese food search queries into English."},
                    {"role": "user", "content": f"Translate this to English: {query}"}
                ],
                api_base=os.getenv("API_BASE")
            )
            query = response["choices"][0]["message"]["content"].strip()

        valid_types = ["dense", "sparse", "image"]
        if request.retrieval_type not in valid_types:
            raise HTTPException(status_code=400, detail="Invalid retrieval type")
        
        embedder = embedder_options[request.retrieval_type]
        query_embedding = embedder.get_query_embedding(query)

        filters = []

        if request.filter_vegan is not None:
            filters.append(models.FieldCondition(
                key="itemMetadata.vegan",
                match=models.MatchValue(value=request.filter_vegan),
            ))
        
        if request.filter_lacFree is not None:
            filters.append(models.FieldCondition(
                key="itemMetadata.lacFree",
                match=models.MatchValue(value=request.filter_lacFree),
            ))
        
        if request.filter_organic is not None:
            filters.append(models.FieldCondition(
                key="itemMetadata.organic",
                match=models.MatchValue(value=request.filter_organic),
            ))

        if request.price_min is not None or request.price_max is not None:
            price_range = models.Range()
            if request.price_min is not None:
                price_range.gte = request.price_min
            if request.price_max is not None:
                price_range.lte = request.price_max
            
            filters.append(models.FieldCondition(
                key="itemMetadata.price",
                range=price_range,
            ))

        filter_condition = models.Filter(must=filters) if filters else None

        results = client.query_points(
            collection_name=request.db_name,
            query=query_embedding,
            using=request.retrieval_type,
            query_filter=filter_condition,
            with_payload=True,
            limit=request.top_k,
        )

        search_results = []
        for result in results.points:
            payload = result.payload
            meta = payload["itemMetadata"]
            
            image_url = None
            if len(meta["images"]) > 0:
                image_url = os.getenv("IMAGE_BASE_PATH") + meta["images"][0]
            
            search_results.append(SearchResult(
                id=str(result.id),
                score=result.score,
                text_field=payload["text_field"],
                vegan=meta["vegan"],
                lacFree=meta["lacFree"],
                organic=meta["organic"],
                price=meta["price"],
                image_url=image_url
            ))

        return SearchResponse(
            query=query,
            results=search_results,
            total_results=len(search_results)
        )

    except Exception as e:
        print(f"Search error: {str(e)}")  # Debug log
        import traceback
        traceback.print_exc()  # Print full traceback
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)