"""Placeholder"""
from dataclasses import dataclass, field
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
from langchain_core.load import dumps, loads
from langchain_core.prompts import ChatPromptTemplate
from pymilvus import MilvusClient
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_milvus import Milvus
from langchain_core.documents import Document

@dataclass
class OnlineRetrieval:
    fusion_template: str = """You are an AI language model assistant. Your task is to generate five 
    different versions of the given user question to retrieve relevant documents from a vector 
    database. By generating multiple perspectives on the user question, your goal is to help
    the user overcome some of the limitations of the distance-based similarity search. 
    Provide these alternative questions separated by newlines. Original question: {question}"""

    answer_template: str = """Here is a set of Q+A pairs:
    {context}
    Use these to synthesize an answer to the question: {question}
    """

    client: MilvusClient = field(
        default_factory=lambda: MilvusClient(uri="./placeholder.db")
    )

    embeddings: HuggingFaceEmbeddings = field(
        default_factory=lambda: HuggingFaceEmbeddings(model_name="BAAI/bge-m3")
    )

    vector_store: Milvus = field(init=False)

    parquet: str = ""

    def __post_init__(self):
        # Hàm này để load embedding rồi mới khởi tạo được vector_store
        self.vector_store = Milvus(
            embedding_function=self.embeddings,
            collection_name="wiki_chunks",
            connection_args={"uri": "http://localhost:19530"},
            vector_field="dense_vector",
            text_field="text",
        )

    def query_expansion(self, question: str) -> list[str]:
        prompt_rag_fusion = ChatPromptTemplate.from_template(self.fusion_template)

        generate_queries = (
            prompt_rag_fusion 
            | ChatOpenAI(temperature=0)
            | StrOutputParser() 
            | (lambda x: [q.strip() for q in x.split("\n") if q.strip()])
        )
        return generate_queries.invoke({"question": question})

    def lexical_search(self, expanded_queries: list[str]) -> list[list[Document]]:
        raise NotImplementedError

    def semantic_search(self, expanded_queries: list[str]) -> list[list[Document]]:
        raise NotImplementedError

    def reciprocal_rank_fusion(self, results: list[list], k=60):
        """ Reciprocal_rank_fusion that takes multiple lists of ranked documents 
        and an optional parameter k used in the RRF formula """
        """code chùa"""
        
        # Initialize a dictionary to hold fused scores for each unique document
        fused_scores = {}

        # Iterate through each list of ranked documents
        for docs in results:
            # Iterate through each document in the list, with its rank (position in the list)
            for rank, doc in enumerate(docs):
                # Convert the document to a string format to use as a key (assumes documents can be serialized to JSON)
                doc_str = dumps(doc)
                # If the document is not yet in the fused_scores dictionary, add it with an initial score of 0
                if doc_str not in fused_scores:
                    fused_scores[doc_str] = 0
                # Retrieve the current score of the document, if any
                previous_score = fused_scores[doc_str]
                # Update the score of the document using the RRF formula: 1 / (rank + k)
                fused_scores[doc_str] += 1 / (rank + k)

        # Sort the documents based on their fused scores in descending order to get the final reranked results
        reranked_results = [
            (loads(doc), score)
            for doc, score in sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
        ]

        # Return the reranked results as a list of tuples, each containing the document and its fused score
        return reranked_results

    def format_qa_pair(self, questions: str, answers: str):
        formatted_string = ""
        for i, (question, answer) in enumerate(zip(questions, answers), start=1):
            formatted_string += f"Question {i}: {question}\nAnswer {i}: {answer}\n\n"
        return formatted_string.strip()

    def retrieve_and_rag(self):
        pass

    def gemini_answering(self, doc: str) -> str:
        import os
        from google import genai

        with genai.Client(api_key=os.environ["GEMINI_API_KEY"]) as client:
            response = client.models.generate_content(
                model=os.environ["GEMINI_MODEL"],
                contents=doc,
            )

            if not response.text:
                raise RuntimeError("Gemini không trả về nội dung văn bản.")

        return response.text

    def run(self, question: str):
        expanded_queries = self.query_expansion(question)
        results = self.reciprocal_rank_fusion(
            self.lexical_search(expanded_queries)
            + self.semantic_search(expanded_queries)
        )
        #answer = self.gemini_answering(results)

