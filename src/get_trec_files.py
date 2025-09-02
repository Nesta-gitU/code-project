# obtain trec ranking files through qdrant, should accept multiple embedding methods, should store embeddings in csv as well as in the db.
import pandas as pd
from embedding_utils.embedders import litellmEmbedder, bm25Embedder, multimodalEmbedder
from item_utils.item_utils import create_text_field
from qdrant_utils.insert_into_database import insert_into_database
from qdrant_utils.qdrant_to_trec import query_collection_to_trec_batch, save_trec_file, query_collection_to_trec_batch_combined
from dotenv import load_dotenv
import os
from pathlib import Path

load_dotenv()


if __name__ == "__main__":
    # here we load the collection, process it with item_utils, then create embeddings which we store in qdrant
    items_df_path = os.path.join(Path(os.getenv("DATA_PATH")), "5k_items_curated.csv")
    queries_df_path = os.path.join(Path(os.getenv("DATA_PATH")), "queries_translated.csv")

    # parameters
    top_k = 50
    trec_output_path = os.path.join(Path(os.getenv("DATA_PATH")), "code-repository", "trec_results_perturbed")
    db_name = "test_all_full9" #9 is old one

    # Boolean flag to decide whether we want to only combine old trecs (not resubmit into database)
    combine_only = False
    # we can decide what to combine by changing the embedders we use below

    # create output path if it doesn't exist
    os.makedirs(trec_output_path, exist_ok=True)

    # load data
    items_df = pd.read_csv(items_df_path)
    queries_df = pd.read_csv(queries_df_path)

    #shorten both of them for testing
    #items_df = items_df.head(15)  # first 15 items
    #queries_df = queries_df.head(5)  # first 5 queries

    # create text field for items
    items_df["text_field"] = items_df.apply(create_text_field, axis=1)

    # choose which embedders to use
    embedders = {
        "sparse": bm25Embedder(items_df, queries_df, re_embed=True),
        "image": multimodalEmbedder(items_df, queries_df, perturbed=False, re_embed=False),
        "dense": litellmEmbedder(items_df, queries_df, perturbed=False, re_embed=False)
    }

    embedding_results = {}

    for name, embedder in embedders.items():
        print(f"Processing embedder: {name}")
        doc_embedding_dict = embedder.get_document_embeddings()
        query_embedding_dict = embedder.get_query_embeddings()
        embedding_results[name] = {
            "doc_embeddings": doc_embedding_dict,
            "query_embeddings": query_embedding_dict
        }
        print(f"Completed embedder: {name}")

    if not combine_only:
        # now we can pass the embedding results to the function that stores them as points in qdrant db
        insert_into_database(items_df, embedding_results, db_name)

        # we can now use the queries to query the qdrant db and obtain trec ranking dataframes for some top k 
        for name, embedder in embedders.items():
            print(f"Querying collection for embedder: {name}")
            query_embedding_dict = embedding_results[name]["query_embeddings"]
            trec_df = query_collection_to_trec_batch(
                query_embeddings_dict=query_embedding_dict,
                collection_name=db_name,
                vector_name=name,
                top_k=top_k,
                exact_search=True,  # use exact search for sparse/BM25
            )
            output_path = os.path.join(trec_output_path, f"trec_results_{name}.txt")
            save_trec_file(trec_df, output_path)
            print(f"Saved TREC results for embedder: {name} to {output_path}")
    else:
        #querry qdrant with a prefetch and query combine
        keys = list(embedders.keys())
        name1, name2 = keys[0], keys[1]
        query_embeddings_dict1 = embedding_results[name1]["query_embeddings"]
        query_embeddings_dict2 = embedding_results[name2]["query_embeddings"]
        
        trec_df = query_collection_to_trec_batch_combined(
            query_embeddings_dict1 = query_embeddings_dict1,
            query_embeddings_dict2 = query_embeddings_dict2,
            collection_name=db_name,
            vector_name1=name1,
            vector_name2=name2,
            top_k=top_k,
            exact_search=True,  # use exact search for sparse/BM25
        )

        output_path = os.path.join(trec_output_path, f"trec_results_{name1}_{name2}_combined.txt")
        save_trec_file(trec_df, output_path)
        print(f"Saved combined TREC results for embedders: {name1} and {name2} to {output_path}")

