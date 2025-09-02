from typing import Dict, List, Any, Union
import pandas as pd
from qdrant_client import QdrantClient
from qdrant_client.models import (
    SearchRequest, NamedVector, NamedSparseVector, SparseVector
)

from qdrant_client.models import (
    QueryRequest, NamedVector, NamedSparseVector, SparseVector
)
import qdrant_client.models as models

from fastembed.sparse.sparse_embedding_base import SparseEmbedding

def _make_search_request(
    vector_name: str,
    embedding: Union[List[float], SparseEmbedding, SparseVector],
    top_k: int,
    exact_search: bool,
) -> QueryRequest:
    if isinstance(embedding, list):
        # Dense embedding
        vector_payload = embedding

    elif isinstance(embedding, SparseEmbedding):
        # Use FastEmbed's as_object() (already in correct dict format)
        vector_payload = SparseVector(**embedding.as_object())
    else:
        raise TypeError(f"Unsupported embedding type: {type(embedding)}")

    params = models.SearchParams(exact=exact_search) 
    return QueryRequest(query=vector_payload, limit=top_k, params=params, using=vector_name)

def query_collection_to_trec_batch(
    query_embeddings_dict: Dict[Any, Union[List[float], SparseVector]],
    collection_name: str,
    vector_name: str,
    top_k: int = 100,
    exact_search: bool = False,
    client_url: str = "http://localhost:6333"
) -> pd.DataFrame:
    client = QdrantClient(url=client_url)
    results = []
    requests = []
    ids = []

    for qid, emb in query_embeddings_dict.items():
        #print(emb, "emb")
        requests.append(_make_search_request(vector_name, emb, top_k, exact_search))
        ids.append(qid)

    #print(requests, "requests")
    batch_results = client.query_batch_points(collection_name=collection_name, requests=requests)

    print(batch_results[0], "batch results")
    

    for qid, hits in zip(ids, batch_results):
        #print(type(hits), "hits")
        #print(hits.points, "hits points")
        for rank, pt in enumerate(hits.points, start=1):
            #pt = pt[1][0]  # unpack from (score, PointStruct) tuple
            #print(rank)
            results.append({
                'query_id': str(qid),
                'Q0': 'Q0',
                'doc_id': str(pt.id),
                'rank': rank,
                'score': float(pt.score),
                'run_name': f"{collection_name}_{vector_name}"
            })

    df = pd.DataFrame(results)
    if not df.empty:
        df['query_id'] = pd.to_numeric(df['query_id'], errors='coerce')
        df = df.sort_values(['query_id', 'rank']).reset_index(drop=True)
    return df


def _make_search_request_prefetch(
    vector_name1: str,
    vector_name2: str,
    embedding1: Union[List[float], SparseEmbedding, SparseVector],
    embedding2: Union[List[float], SparseEmbedding, SparseVector],
    top_k: int,
    exact_search: bool,
) -> QueryRequest:
    
    if isinstance(embedding1, list):
        # Dense embedding
        vector_payload1 = embedding1

    elif isinstance(embedding1, SparseEmbedding):
        # Use FastEmbed's as_object() (already in correct dict format)
        vector_payload1 = SparseVector(**embedding1.as_object())
    else:
        raise TypeError(f"Unsupported embedding type: {type(embedding1)}")
    
    if isinstance(embedding2, list):
        # Dense embedding
        vector_payload2 = embedding2

    elif isinstance(embedding2, SparseEmbedding):
        # Use FastEmbed's as_object() (already in correct dict format)
        vector_payload2 = SparseVector(**embedding2.as_object())
    else:
        raise TypeError(f"Unsupported embedding type: {type(embedding1)}")

    params = models.SearchParams(exact=exact_search) 
    prefetch_list = [
        models.Prefetch(
            query=vector_payload1,
            using=vector_name1,
            limit=top_k
        ),
        models.Prefetch(
            query=vector_payload2,  # <-- dense vector
            using=vector_name2,
            limit=top_k,
        ),
    ]

    return QueryRequest(prefetch=prefetch_list, query=models.FusionQuery(fusion=models.Fusion.DBSF), limit=top_k, params=params)

def query_collection_to_trec_batch_combined(
    query_embeddings_dict1: Dict[Any, Union[List[float], SparseVector]],
    query_embeddings_dict2: Dict[Any, Union[List[float], SparseVector]],
    collection_name: str,
    vector_name1: str,
    vector_name2: str,
    top_k: int = 100,
    exact_search: bool = False,
    client_url: str = "http://localhost:6333"
) -> pd.DataFrame:
    client = QdrantClient(url=client_url)
    results = []
    requests = []
    ids = []

    for qid, emb1 in query_embeddings_dict1.items():
        emb2 = query_embeddings_dict2[qid]
        #q_ids will match
        requests.append(_make_search_request_prefetch(vector_name1, vector_name2, emb1, emb2, top_k, exact_search))
        ids.append(qid)

    #print(requests, "requests")
    batch_results = client.query_batch_points(collection_name=collection_name, requests=requests)

    print(batch_results[0], "batch results")
    

    for qid, hits in zip(ids, batch_results):
        #print(type(hits), "hits")
        #print(hits.points, "hits points")
        for rank, pt in enumerate(hits.points, start=1):
            #pt = pt[1][0]  # unpack from (score, PointStruct) tuple
            #print(rank)
            results.append({
                'query_id': str(qid),
                'Q0': 'Q0',
                'doc_id': str(pt.id),
                'rank': rank,
                'score': float(pt.score),
                'run_name': f"{collection_name}_{vector_name1}_{vector_name2}_prefetch"
            })

    df = pd.DataFrame(results)
    if not df.empty:
        df['query_id'] = pd.to_numeric(df['query_id'], errors='coerce')
        df = df.sort_values(['query_id', 'rank']).reset_index(drop=True)
    return df

def save_trec_file(trec_df: pd.DataFrame, output_path: str) -> None:
    print(trec_df.head())
    trec_df.to_csv(
        output_path,
        sep=' ',
        header=False,
        index=False,
        columns=['query_id', 'Q0', 'doc_id', 'rank', 'score', 'run_name']
    )
