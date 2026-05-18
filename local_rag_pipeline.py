import argparse
import os
import re
import textwrap
from pathlib import Path
from time import perf_counter as timer

import fitz
import numpy as np
import pandas as pd
import requests
import torch
from sentence_transformers import SentenceTransformer, util
from spacy.lang.en import English
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from transformers.utils import is_flash_attn_2_available


def text_formatter(text: str) -> str:
    return text.replace("\n", " ").strip()


def download_pdf(pdf_path: str, url: str) -> None:
    if os.path.exists(pdf_path):
        print(f"File found: {pdf_path}")
        return

    print(f"Downloading PDF to {pdf_path}")
    response = requests.get(url, timeout=60)
    response.raise_for_status()

    with open(pdf_path, "wb") as file:
        file.write(response.content)

    print(f"Downloaded: {pdf_path}")


def open_and_read_pdf(pdf_path: str, page_offset: int = 41) -> list[dict]:
    doc = fitz.open(pdf_path)
    pages_and_texts = []

    for page_number, page in tqdm(enumerate(doc), total=len(doc)):
        text = text_formatter(page.get_text())
        pages_and_texts.append(
            {
                "page_number": page_number - page_offset,
                "page_char_count": len(text),
                "page_word_count": len(text.split(" ")),
                "page_sentence_count_raw": len(text.split(". ")),
                "page_token_count": len(text) / 4,
                "text": text,
            }
        )

    doc.close()
    return pages_and_texts


def create_sentencizer() -> English:
    nlp = English()
    nlp.add_pipe("sentencizer")
    return nlp


def add_sentences_to_pages(pages_and_texts: list[dict], nlp: English) -> list[dict]:
    for item in tqdm(pages_and_texts):
        item["sentences"] = [str(sentence) for sentence in nlp(item["text"]).sents]
        item["page_sentence_count_spacy"] = len(item["sentences"])
    return pages_and_texts


def split_list(input_list: list, slice_size: int) -> list[list[str]]:
    return [input_list[i : i + slice_size] for i in range(0, len(input_list), slice_size)]


def add_sentence_chunks(pages_and_texts: list[dict], chunk_size: int) -> list[dict]:
    for item in tqdm(pages_and_texts):
        item["sentence_chunks"] = split_list(item["sentences"], chunk_size)
        item["num_chunks"] = len(item["sentence_chunks"])
    return pages_and_texts


def create_chunks(pages_and_texts: list[dict]) -> list[dict]:
    pages_and_chunks = []

    for item in tqdm(pages_and_texts):
        for sentence_chunk in item["sentence_chunks"]:
            joined_sentence_chunk = "".join(sentence_chunk).replace("  ", " ").strip()
            joined_sentence_chunk = re.sub(r"\.([A-Z])", r". \1", joined_sentence_chunk)

            pages_and_chunks.append(
                {
                    "page_number": item["page_number"],
                    "sentence_chunk": joined_sentence_chunk,
                    "chunk_char_count": len(joined_sentence_chunk),
                    "chunk_word_count": len(joined_sentence_chunk.split(" ")),
                    "chunk_token_count": len(joined_sentence_chunk) / 4,
                }
            )

    return pages_and_chunks


def filter_chunks(pages_and_chunks: list[dict], min_token_length: int) -> list[dict]:
    return [item for item in pages_and_chunks if item["chunk_token_count"] > min_token_length]


def save_embeddings(pages_and_chunks: list[dict], embedding_model: SentenceTransformer, output_path: str, batch_size: int) -> None:
    text_chunks = [item["sentence_chunk"] for item in pages_and_chunks]
    text_chunk_embeddings = embedding_model.encode(text_chunks, batch_size=batch_size, convert_to_tensor=False, show_progress_bar=True)

    for item, embedding in zip(pages_and_chunks, text_chunk_embeddings):
        item["embedding"] = embedding.astype(np.float32)

    df = pd.DataFrame(pages_and_chunks)
    df["embedding"] = df["embedding"].apply(lambda x: " ".join(map(str, x)))
    df.to_csv(output_path, index=False)
    print(f"Saved embeddings: {output_path}")


def load_embeddings(embedding_path: str, device: str) -> tuple[list[dict], torch.Tensor]:
    df = pd.read_csv(embedding_path)
    df["embedding"] = df["embedding"].apply(lambda x: np.fromstring(x, sep=" "))
    pages_and_chunks = df.to_dict(orient="records")
    embeddings = torch.tensor(np.array(df["embedding"].tolist()), dtype=torch.float32).to(device)
    return pages_and_chunks, embeddings


def build_embedding_store(pdf_path: str, embedding_path: str, embedding_model_name: str, device: str, chunk_size: int, min_token_length: int, batch_size: int, page_offset: int) -> tuple[list[dict], torch.Tensor, SentenceTransformer]:
    pages_and_texts = open_and_read_pdf(pdf_path, page_offset=page_offset)
    nlp = create_sentencizer()
    pages_and_texts = add_sentences_to_pages(pages_and_texts, nlp)
    pages_and_texts = add_sentence_chunks(pages_and_texts, chunk_size)
    pages_and_chunks = create_chunks(pages_and_texts)
    pages_and_chunks = filter_chunks(pages_and_chunks, min_token_length)
    embedding_model = SentenceTransformer(model_name_or_path=embedding_model_name, device=device)
    save_embeddings(pages_and_chunks, embedding_model, embedding_path, batch_size=batch_size)
    pages_and_chunks, embeddings = load_embeddings(embedding_path, device)
    return pages_and_chunks, embeddings, embedding_model


def retrieve_relevant_resources(query: str, embeddings: torch.Tensor, model: SentenceTransformer, n_resources_to_return: int = 5, print_time: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    if len(embeddings) == 0:
        raise ValueError("No embeddings were loaded. Rebuild the embedding store or check the embedding CSV.")

    n_resources_to_return = min(n_resources_to_return, len(embeddings))
    query_embedding = model.encode(query, convert_to_tensor=True)
    start_time = timer()
    dot_scores = util.dot_score(query_embedding, embeddings)[0]
    end_time = timer()

    if print_time:
        print(f"Search completed in {end_time - start_time:.5f} seconds across {len(embeddings)} embeddings")

    scores, indices = torch.topk(dot_scores, k=n_resources_to_return)
    return scores, indices


def print_wrapped(text: str, wrap_length: int = 90) -> None:
    print(textwrap.fill(text, wrap_length))


def print_top_results(query: str, embeddings: torch.Tensor, pages_and_chunks: list[dict], model: SentenceTransformer, n_resources_to_return: int) -> None:
    scores, indices = retrieve_relevant_resources(query, embeddings, model, n_resources_to_return)
    print(f"\nQuery: {query}\n")

    for score, index in zip(scores, indices):
        item = pages_and_chunks[int(index)]
        print(f"Score: {score:.4f}")
        print_wrapped(item["sentence_chunk"])
        print(f"Page number: {item['page_number']}\n")


def select_llm_model_id(model_id: str | None) -> tuple[str, bool]:
    if model_id:
        return model_id, False

    if not torch.cuda.is_available():
        return "google/gemma-2b-it", False

    gpu_memory_bytes = torch.cuda.get_device_properties(0).total_memory
    gpu_memory_gb = round(gpu_memory_bytes / (2**30))

    if gpu_memory_gb < 8.1:
        return "google/gemma-2b-it", True
    if gpu_memory_gb < 19.0:
        return "google/gemma-2b-it", False
    return "google/gemma-7b-it", False


def get_attention_implementation() -> str:
    if torch.cuda.is_available() and is_flash_attn_2_available() and torch.cuda.get_device_capability(0)[0] >= 8:
        return "flash_attention_2"
    return "sdpa"


def load_llm(model_id: str | None) -> tuple[AutoTokenizer, AutoModelForCausalLM]:
    selected_model_id, use_quantization_config = select_llm_model_id(model_id)
    quantization_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16) if use_quantization_config else None
    tokenizer = AutoTokenizer.from_pretrained(selected_model_id)
    model = AutoModelForCausalLM.from_pretrained(
        selected_model_id,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        quantization_config=quantization_config,
        low_cpu_mem_usage=False,
        attn_implementation=get_attention_implementation(),
    )

    if torch.cuda.is_available() and not use_quantization_config:
        model.to("cuda")

    return tokenizer, model


def prompt_formatter(query: str, context_items: list[dict], tokenizer: AutoTokenizer) -> str:
    context = "- " + "\n- ".join([item["sentence_chunk"] for item in context_items])
    base_prompt = f"""Based on the following context items, answer the query clearly and accurately.
Use only the provided context. If the answer is not available in the context, say that the provided document context does not contain enough information.

Context items:
{context}

User query: {query}
Answer:"""
    dialogue_template = [{"role": "user", "content": base_prompt}]
    return tokenizer.apply_chat_template(conversation=dialogue_template, tokenize=False, add_generation_prompt=True)


def ask(query: str, embeddings: torch.Tensor, pages_and_chunks: list[dict], embedding_model: SentenceTransformer, tokenizer: AutoTokenizer, llm_model: AutoModelForCausalLM, n_resources_to_return: int, temperature: float, max_new_tokens: int) -> tuple[str, list[dict]]:
    scores, indices = retrieve_relevant_resources(query, embeddings, embedding_model, n_resources_to_return, print_time=False)
    context_items = [pages_and_chunks[int(i)] for i in indices]

    for score, item in zip(scores, context_items):
        item["score"] = float(score.detach().cpu())

    prompt = prompt_formatter(query, context_items, tokenizer)
    target_device = "cuda" if torch.cuda.is_available() else "cpu"
    input_ids = tokenizer(prompt, return_tensors="pt").to(target_device)

    outputs = llm_model.generate(
        **input_ids,
        temperature=temperature,
        do_sample=True,
        max_new_tokens=max_new_tokens,
    )

    output_text = tokenizer.decode(outputs[0])
    output_text = output_text.replace(prompt, "").replace("<bos>", "").replace("<eos>", "").strip()
    return output_text, context_items


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a local retrieval-augmented generation pipeline over a PDF.")
    parser.add_argument("--pdf-path", default="nutrition.pdf")
    parser.add_argument("--pdf-url", default="https://pressbooks.oer.hawaii.edu/humannutrition2/open/download?type=pdf")
    parser.add_argument("--embedding-path", default="text_chunks_and_embeddings_df.csv")
    parser.add_argument("--embedding-model", default="all-mpnet-base-v2")
    parser.add_argument("--llm-model", default=None)
    parser.add_argument("--query", default="What are the macronutrients, and what roles do they play in the human body?")
    parser.add_argument("--chunk-size", type=int, default=10)
    parser.add_argument("--min-token-length", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--page-offset", type=int, default=41)
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--retrieval-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    download_pdf(args.pdf_path, args.pdf_url)

    if args.rebuild or not Path(args.embedding_path).exists():
        pages_and_chunks, embeddings, embedding_model = build_embedding_store(
            pdf_path=args.pdf_path,
            embedding_path=args.embedding_path,
            embedding_model_name=args.embedding_model,
            device=device,
            chunk_size=args.chunk_size,
            min_token_length=args.min_token_length,
            batch_size=args.batch_size,
            page_offset=args.page_offset,
        )
    else:
        pages_and_chunks, embeddings = load_embeddings(args.embedding_path, device)
        embedding_model = SentenceTransformer(model_name_or_path=args.embedding_model, device=device)

    if args.retrieval_only:
        print_top_results(args.query, embeddings, pages_and_chunks, embedding_model, args.top_k)
        return

    tokenizer, llm_model = load_llm(args.llm_model)
    answer, context_items = ask(
        query=args.query,
        embeddings=embeddings,
        pages_and_chunks=pages_and_chunks,
        embedding_model=embedding_model,
        tokenizer=tokenizer,
        llm_model=llm_model,
        n_resources_to_return=args.top_k,
        temperature=args.temperature,
        max_new_tokens=args.max_new_tokens,
    )

    print(f"\nQuery: {args.query}\n")
    print("Answer:\n")
    print_wrapped(answer)
    print("\nSources:\n")

    for item in context_items:
        print(f"Page {item['page_number']} | Score {item['score']:.4f}")
        print_wrapped(item["sentence_chunk"][:500])
        print()


if __name__ == "__main__":
    main()
