from abc import ABC, abstractmethod
from typing import Any, List, Tuple
import pandas as pd
import json

from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, SparseVectorParams, Distance, PointStruct, Modifier


def insert_into_database(items_df: pd.DataFrame, embeddings_dict: dict, collection_name: str, batch_size: int = 200):
    client = QdrantClient(url="http://localhost:6333", timeout=100.0)

    # Separate configs for dense and sparse
    vectors_config = {}
    sparse_vectors_config = {}

    for name, data in embeddings_dict.items():
        if "sparse" in name.lower():
            sparse_vectors_config[name] = SparseVectorParams(
                modifier=Modifier.IDF  # optional, only for sparse
            )
        else:
            #print(data["doc_embeddings"].keys(), "data doc embeddings")
            print(name, len(data["doc_embeddings"][0]), "len data doc embeddings")
            vectors_config[name] = VectorParams(
                size=len(data["doc_embeddings"][0]),  # no need for .tolist()
                distance=Distance.DOT
            )

    if not client.collection_exists(collection_name=collection_name):
        client.create_collection(
            collection_name=collection_name,
            vectors_config=vectors_config if vectors_config else None,
            sparse_vectors_config=sparse_vectors_config if sparse_vectors_config else None
        )

    # get total doc length is length of items_df
    total_docs = len(items_df)

    def make_point(i: int) -> PointStruct:
        payload = items_df.iloc[i].to_dict()

        # flatten JSON strings if needed
        if isinstance(payload.get("itemMetadata"), str):
            payload["itemMetadata"] = json.loads(payload["itemMetadata"])
        if isinstance(payload.get("itemProfile"), str):
            payload["itemProfile"] = json.loads(payload["itemProfile"])
        payload.pop("embedding", None)

        payload["itemMetadata"]["vegan"] = bool(payload["itemMetadata"]["vegan"])
        payload["itemMetadata"]["lacFree"] = bool(payload["itemMetadata"]["lacFree"])
        payload["itemMetadata"]["organic"] = bool(payload["itemMetadata"]["organic"])
        payload["itemMetadata"]["price"] = float(payload["itemMetadata"]["price"])

        vector_dict = {}
        for name, data in embeddings_dict.items():
            doc_embeddings = data["doc_embeddings"]
            if i in doc_embeddings:
                if "sparse" in name.lower():
                    vector_dict[name] = doc_embeddings[i].as_object()
                else:
                    vector_dict[name] = doc_embeddings[i]
        return PointStruct(id=i, vector=vector_dict, payload=payload)

    # batch insert
    for start in range(0, total_docs, batch_size):
        end = min(start + batch_size, total_docs)
        batch_points = [make_point(i) for i in range(start, end)]
        client.upsert(collection_name=collection_name, points=batch_points, wait=True)
        print(f"Inserted {end} / {total_docs} points")