# using the indexed collection in the database, create a simple commandline app that retrieves the top k document for a given query and 
# does ranking. Would be nice if we could display images, maybe though an htlm page or something.

#do this now such that I can test if the retrieval system works, then after I know it works I can do some evals.
import pandas 
import numpy as np
import os
import json
import litellm
import sys, os
import argparse
from dotenv import load_dotenv
load_dotenv()
import os
from pathlib import Path

from qdrant_client import QdrantClient
import qdrant_client.models as models
from fastembed.sparse import SparseEmbedding

from embedding_utils.embedders import litellmEmbedder, bm25Embedder, multimodalEmbedder

client = QdrantClient(url="http://localhost:6333", timeout=1000)

items_df_path = os.path.join(Path(os.getenv("DATA_PATH")), "5k_items_curated.csv")
queries_df_path = os.path.join(Path(os.getenv("DATA_PATH")), "queries_translated.csv")

embedder_options = {
    "dense": litellmEmbedder(items_df_path, queries_df_path, re_embed=False),
    "sparse": bm25Embedder(items_df_path, queries_df_path, re_embed=False),
    "image": multimodalEmbedder(items_df_path, queries_df_path, re_embed=False)
}

if __name__ == "__main__":
    

    #example usage: python your_script.py  --query "Batatas fritas de rua carregadas"  --retrieval_type dense 
    parser = argparse.ArgumentParser(description="search for food items in qdrant database")
    parser.add_argument("--query", required=True, help="The query text to search for")
    parser.add_argument("--translate_query", action='store_true', help="Whether to translate the query to english")

    parser.add_argument("--retrieval_type", required=True, choices=embedder_options.keys(), help="Type of retrieval to perform")
    parser.add_argument("--db_name", required=False, default="test_all_full9", help="Name of the Qdrant database to use")
    parser.add_argument("--top_k", type=int, default=5, help="Number of top results to retrieve")

    #filtering options
        # e.g., --filter_vegan True --filter_lacFree True --filter_organic False --price <10 [or >10 or =<10 or =>10]
    parser.add_argument("--filter_vegan", type=bool, help="Filter for vegan items")
    parser.add_argument("--filter_lacFree", type=bool, help="Filter for lactose-free items")
    parser.add_argument("--filter_organic", type=bool, help="Filter for organic items")
    parser.add_argument("--price_filter", type=str, help="Price filter in the format lt10, gt10, lte10, gte10")

    args = parser.parse_args()

    if args.translate_query:
        response = litellm.completion(
            model="gpt-4.1-mini",
            messages=[
                {"role": "system", "content": "You are a translation assistant that translates Brazilian Portuguese food search queries into English."},
                {"role": "user", "content": f"Translate this to English: {args.query}"}
            ],
            api_base=os.getenv("API_BASE")
            )

        args.query = response["choices"][0]["message"]["content"].strip()
        print(f"Translated query: {args.query}")

    embedder = embedder_options[args.retrieval_type]
    
    query_embedding = embedder.get_query_embedding(args.query)

    # add filtering

    filters = []

    if args.filter_vegan is not None:
        filters.append(models.FieldCondition(
            key="itemMetadata.vegan",
            match=models.MatchValue(value=args.filter_vegan),
        ))
    if args.filter_lacFree is not None:
        filters.append(models.FieldCondition(
            key="itemMetadata.lacFree",
            match=models.MatchValue(value=args.filter_lacFree),
        ))
    if args.filter_organic is not None:
        filters.append(models.FieldCondition(
            key="itemMetadata.organic",
            match=models.MatchValue(value=args.filter_organic),
        ))
    if args.price_filter is not None:
        if args.price_filter.startswith("lte"):
            price_value = float(args.price_filter[3:])
            filters.append(models.FieldCondition(
                key="itemMetadata.price",
                range=models.Range(
                    lte=price_value,
                ),
            ))
        elif args.price_filter.startswith("gte"):
            price_value = float(args.price_filter[3:])
            filters.append(models.FieldCondition(
                key="itemMetadata.price",
                range=models.Range(
                    gte=price_value,
                ),
            ))
        elif args.price_filter.startswith("lt"):
            price_value = float(args.price_filter[2:])
            filters.append(models.FieldCondition(
                key="itemMetadata.price",
                range=models.Range(
                    lt=price_value,
                ),
            ))
        elif args.price_filter.startswith("gt"):
            price_value = float(args.price_filter[2:])
            filters.append(models.FieldCondition(
                key="itemMetadata.price",
                range=models.Range(
                    gt=price_value,
                ),
            ))
        else:
            print("Invalid price filter format. Use one of: <10, >10, <=10, >=10")
            print("continuing without price filter.")

    filter = models.Filter(
        must=filters
    )

    results = client.query_points(
        collection_name=args.db_name,
        query=query_embedding,
        using=args.retrieval_type,
        query_filter=filter,
        with_payload=True,
        limit=10,
        search_params=models.SearchParams(exact=True)
    )
    
    for result in results.points:
        payload = result.payload
        text_field = payload["text_field"]
        vegan = payload["itemMetadata"]["vegan"]
        lacFree = payload["itemMetadata"]["lacFree"]
        organic = payload["itemMetadata"]["organic"]
        price = payload["itemMetadata"]["price"]
        print(f"ID: {result.id}, Score: {result.score}\nText Field: {text_field}\nVegan: {vegan}, Lactose Free: {lacFree}, Organic: {organic}, Price: {price}")
        print("====================================")
        #also print the image url
        meta = payload["itemMetadata"]
        if len(meta["images"]) > 0:
            url = os.getenv("IMAGE_BASE_PATH") + meta["images"][0]
            print(f"Image URL: {url}")
        print("====================================")
        print("\n")
        
    