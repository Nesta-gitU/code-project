from abc import ABC, abstractmethod
from typing import Any, List, Tuple, Dict
import pandas as pd
import os
import numpy as np
import json

import litellm
from litellm import embedding, Router
from api_cost_utils.cost_tracker import ExcelBudgetLogger

import torch
from transformers import AutoModel, AutoProcessor
from transformers.image_utils import load_image
from PIL import Image
from tqdm import tqdm

from fastembed import SparseTextEmbedding
from qdrant_client.models import models
from dotenv import load_dotenv

load_dotenv()  

class StandardEmbedder(ABC):
    def __init__(self, items_df: pd.DataFrame, queries_df: pd.DataFrame, re_embed: bool = False) -> None:
        #note, we expect the items_df and queries_df to be preprocessed already

        self.items_df = items_df
        self.queries_df = queries_df
        self.re_embed = re_embed

    @abstractmethod
    def get_document_embeddings(self) -> Dict[Any, List[float]]:
        """
        action: saves document embeddings to a json file

        Return dictionary with document_id as key and embedding as value.
        - key: document ID from items_df
        - value: embedding as list of floats
        """
        pass

    @abstractmethod
    def get_query_embeddings(self) -> Dict[Any, List[float]]:
        """
        action: saves query embeddings to a json file

        Return dictionary with query_id as key and embedding as value.
        - key: query ID from queries_df
        - value: embedding as list of floats
        """
        pass

    @abstractmethod
    def get_query_embedding(self, query: str) -> List[float]:
        """
        Return embedding for a single query string.
        """
        pass


class litellmEmbedder(StandardEmbedder):
    def __init__(self, items_df: pd.DataFrame, queries_df: pd.DataFrame, re_embed: bool = False, perturbed: bool = False, model_name: str = "text-embedding-3-large") -> None:
        super().__init__(items_df, queries_df, re_embed)

        self.model = model_name
        self.api_base = os.getenv("API_BASE")
        if perturbed:
            self.storage_path = f"/embedding_storage_perturbed/litellm/{model_name}"
        else:
            self.storage_path = f"/embedding_storage/litellm/{model_name}"

        # Enable the callback once at startup
        #logger = ExcelBudgetLogger()
        #litellm.success_callback = [logger] 

    def get_document_embeddings(self) -> Dict[Any, List[float]]:
        """
        action: saves document embeddings to a json file

        Return dictionary with document_id as key and embedding as value.
        - key: document ID from items_df
        - value: embedding as list of floats
        """
        if not self.re_embed:
            if os.path.exists(f".{self.storage_path}/document_embeddings.json"):
                with open(f".{self.storage_path}/document_embeddings.json", 'r') as f:
                    data = json.load(f)
                    data = {int(k): v for k, v in data.items()}
                    
                    return data
        

        #resp = litellm.embedding(
        #    model =self.model,
        #    input = self.items_df["text_field"].tolist(),
        #    api_base=self.api_base
        #)

        #concat the embeddings back to the df, we need to unroll only the embedding from the response object
        #document_embeddings = [item['embedding'] for item in resp['data']]
        #document_ids = np.arange(len(document_embeddings)).tolist() #-> each document has an embedding in this case, so you can just use index
        texts = (
            self.items_df["text_field"]
            .fillna("")   # no NaN
            .astype(str)  # enforce str
            .tolist()
        )

        router = Router(
            model_list=[
                {
                    "model_name": self.model,
                    "litellm_params": {
                        "model": self.model,
                        "api_base": os.getenv("API_BASE")
                    },
                    "rpm": 9,   # requests per minute cap
                    "tpm": 80000  # tokens per minute cap (optional)
                }
            ]
        )

        embeddings = []
        for i in range(0, len(texts), 500):   # <=500 per call is safe
            batch = texts[i:i+500]
            resp = router.embedding(
                model=self.model,
                input=batch,
                api_base=self.api_base
            )
            embeddings.extend([d["embedding"] for d in resp["data"]])

        document_ids = list(range(len(embeddings)))

        # store embeddings in a json file
        os.makedirs(f".{self.storage_path}", exist_ok=True)
        embeddings_dict = dict(zip(document_ids, embeddings))
        with open(f".{self.storage_path}/document_embeddings.json", 'w') as f:
            json.dump(embeddings_dict, f)

        return embeddings_dict
    
    def get_query_embeddings(self) -> Dict[Any, List[float]]:
        """
        action: saves query embeddings to a json file

        Return dictionary with query_id as key and embedding as value.
        - key: query ID from queries_df
        - value: embedding as list of floats
        """
        if not self.re_embed:
            if os.path.exists(f".{self.storage_path}/query_embeddings.json"):
                with open(f".{self.storage_path}/query_embeddings.json", 'r') as f:
                    data = json.load(f)
                    data = {int(k): v for k, v in data.items()}
                    return data
        

        resp = litellm.embedding(
            model =self.model,
            input = self.queries_df["search_term_pt"].tolist(),
            api_base=self.api_base
        )

        #concat the embeddings back to the df, we need to unroll only the embedding from the response object
        query_embeddings = [item['embedding'] for item in resp['data']]
        query_ids = np.arange(len(query_embeddings)).tolist() #-> each query has an embedding in this case, so you can just use index

        # store embeddings in a json file
        os.makedirs(f".{self.storage_path}", exist_ok=True)
        embeddings_dict = dict(zip(query_ids, query_embeddings))
        with open(f".{self.storage_path}/query_embeddings.json", 'w') as f:
            json.dump(embeddings_dict, f)

        return embeddings_dict

    def get_query_embedding(self, query: str) -> List[float]:
        """
        Return embedding for a single query string.
        """
        resp = litellm.embedding(
            model =self.model,
            input = [query],
            api_base=self.api_base
        )
        return resp['data'][0]['embedding']
    

class multimodalEmbedder(StandardEmbedder):
    def __init__(self, items_df: pd.DataFrame, queries_df: pd.DataFrame, re_embed: bool = False, perturbed: bool = False, model_name: str = "google/siglip2-base-patch16-naflex") -> None:
        super().__init__(items_df, queries_df, re_embed)
        
        self.model = model_name

        torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.model = AutoModel.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
        ).to(self.device).eval()

        self.processor = AutoProcessor.from_pretrained(model_name)

        if perturbed:
            self.storage_path = f"/embedding_storage_perturbed/multimodal/{model_name.replace('/', '_')}"
        else:
            self.storage_path = f"/embedding_storage/multimodal/{model_name.replace('/', '_')}"


    @torch.no_grad()
    def encode_image_urls(self, urls, ids, batch_size=500):
        vecs, kept_ids = [], []
        for i in tqdm(range(0, len(urls), batch_size)):
            batch = urls[i:i+batch_size]
            batch_ids = ids[i:i+batch_size]
            images = []
            valid_ids = []
            for j, (u, doc_id) in enumerate(zip(batch, batch_ids)):
                try:
                    images.append(load_image(u).convert("RGB"))
                    valid_ids.append(doc_id)  # keep doc_id, not positional i+j
                except Exception as e:
                    print(f"Error loading image {u}: {e}")
                    continue
            if len(images) == 0:
                continue

            inputs = self.processor(images=images, return_tensors="pt").to(self.device)
            emb = self.model.get_image_features(**inputs)
            emb = torch.nn.functional.normalize(emb, dim=-1)
            vecs.append(emb.cpu())
            kept_ids.extend(valid_ids)

        vecs = torch.cat(vecs, 0).numpy()
        return kept_ids, vecs


    # 3) Text -> embedding (batched)
    @torch.no_grad()
    def encode_texts(self, texts, batch_size=128, max_len=64):
        vecs = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            inputs = self.processor(
                text=batch,
                #padding=True,
                padding="max_length",
                truncation=True,
                return_tensors="pt"
            ).to(self.device)

            emb = self.model.get_text_features(**inputs)              # [B, D]
            emb = torch.nn.functional.normalize(emb, dim=-1)
            vecs.append(emb.cpu())

        vecs = torch.cat(vecs, 0).numpy()
        return vecs
    
    def get_document_embeddings(self) -> Dict[Any, List[float]]:
        """
        action: saves document (in this case thus image embeddings) embeddings to a json file
        Return dictionary with document_id as key and embedding as value.
        - key: document ID from items_df
        - value: embedding as list of floats
        """

        if not self.re_embed:
            if os.path.exists(f".{self.storage_path}/document_embeddings.json"):
                with open(f".{self.storage_path}/document_embeddings.json", 'r') as f:
                    data = json.load(f)
                    data = {int(k): v for k, v in data.items()}
                    return data
                
            
        image_urls = []
        doc_ids = []
        for row_idx in range(len(self.items_df)):
            meta = json.loads(self.items_df.iloc[row_idx]["itemMetadata"])
            if len(meta["images"]) > 0:
                url = os.getenv("IMAGE_BASE_PATH") + meta["images"][0]
                image_urls.append(url)
                doc_ids.append(row_idx)  # keep track of original doc id

        img_ids, img_vecs = self.encode_image_urls(image_urls, doc_ids, batch_size=200)  # img_vecs: (N, D) float32
        assert len(img_ids) == img_vecs.shape[0]

        # store embeddings in a json file
        os.makedirs(f".{self.storage_path}", exist_ok=True)
        embeddings_dict = dict(zip(img_ids, img_vecs.tolist()))
        with open(f".{self.storage_path}/document_embeddings.json", 'w') as f:
            json.dump(embeddings_dict, f)

        return embeddings_dict
    
    def get_query_embeddings(self) -> Dict[Any, List[float]]:
        """
        action: saves query embeddings to a json file
        Return dictionary with query_id as key and embedding as value.
        - key: query ID from queries_df
        - value: embedding as list of floats
        """
        if not self.re_embed:
            if os.path.exists(f".{self.storage_path}/query_embeddings.json"):
                with open(f".{self.storage_path}/query_embeddings.json", 'r') as f:
                    data = json.load(f)
                    data = {int(k): v for k, v in data.items()}
                    return data
        #
        query_texts = self.queries_df["translation"].tolist()
        print(query_texts, "query texts")
        new_query_text = []
        for query in query_texts:
            #add a photo of ... , for better retrieval
            query = "a photo of " + query
            new_query_text.append(query)
        
        query_texts = new_query_text
        print(query_texts, "new query texts")
        query_vecs = self.encode_texts(query_texts, batch_size=128)  # query_vecs: (N, D) float32
        query_ids = np.arange(len(query_vecs)).tolist() #-> each query has an embedding in this case, so you can just use index

        # store embeddings in a json file
        os.makedirs(f".{self.storage_path}", exist_ok=True)
        embeddings_dict = dict(zip(query_ids, query_vecs.tolist()))
        with open(f".{self.storage_path}/query_embeddings.json", 'w') as f:
            json.dump(embeddings_dict, f)

        return embeddings_dict
    
    def get_query_embedding(self, query: str) -> List[float]:
        """
        Return embedding for a single query string.
        """
        query_vec = self.encode_texts([query], batch_size=1)  # query_vecs: (1, D) float32
        print("the querry vec is", query_vec)
        return query_vec[0]
    

class bm25Embedder(StandardEmbedder):
    def __init__(self, items_df: pd.DataFrame, queries_df: pd.DataFrame, perturbed: bool = False, re_embed: bool = False) -> None:
        super().__init__(items_df, queries_df, re_embed)
        #bm25 is really fast, no need to store embeddings in csv, just do it on the fly
        self.embedding_model = SparseTextEmbedding("Qdrant/bm25")

    def get_document_embeddings(self) -> Dict[Any, List[float]]:
        """
        action: saves document embeddings to a json file
        Return dictionary with document_id as key and embedding as value.
        - key: document ID from items_df
        - value: embedding as list of floats
        """

        document_texts = self.items_df["text_field"].tolist()

        document_embeddings = list(self.embedding_model.embed(doc for doc in document_texts))
        document_ids = np.arange(len(document_embeddings)).tolist() #-> each document has an embedding in this case, so you can just use index

        # store embeddings in a json file
        embeddings_dict = dict(zip(document_ids, document_embeddings))
        return embeddings_dict
    
    def get_query_embeddings(self) -> Dict[Any, List[float]]:
        """
        action: saves query embeddings to a json file
        Return dictionary with query_id as key and embedding as value.
        - key: query ID from queries_df
        - value: embedding as list of floats
        """
        
        query_texts = self.queries_df["search_term_pt"].tolist()
        query_embeddings = list(self.embedding_model.query_embed(doc for doc in query_texts)) #TODO: this might not work
        
        query_ids = np.arange(len(query_embeddings)).tolist() #-> each query has an embedding in this case, so you can just use index

        # store embeddings in a json file

        embeddings_dict = dict(zip(query_ids, query_embeddings))

        return embeddings_dict
    
    def get_query_embedding(self, query: str) -> List[float]:
        """
        Return embedding for a single query string.
        """
        query_vec = next(self.embedding_model.query_embed(query)) # this seems correct, it works in the eda notebook
        return models.SparseVector(**query_vec.as_object())
        




    


                
        
        
