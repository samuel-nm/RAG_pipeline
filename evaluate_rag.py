from ragas import SingleTurnSample, EvaluationDataset, evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_recall,
    context_precision,
)

from main import ask_rag
from langchain_ollama import OllamaEmbeddings, ChatOllama

from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper


evaluator_embeddings = OllamaEmbeddings(
    model="nomic-embed-text", base_url="http://localhost:11434"
)

# evaluator_embeddings = LangchainEmbeddingsWrapper(evaluator_embeddings)

evaluator_llm = ChatOllama(
    model="qwen2.5:0.5b", temperature=0, base_url="http://localhost:11434"
)

# evaluator_llm = LangchainLLMWrapper(evaluator_llm)

test_dataset = [
    {
        "query": "for divorce registration if the applicant doesn't have a regular residency ID for that administrative area what can they do to get a service ?",
        "reference": "they can register by confirming the site is located within the jurisdiction of the registration office and by providing evidence proving they are employees of the camp, project, or factory",
    },
    {
        "query": "Can a factory or camp employee register a divorce without a local residency ID?",
        "reference": "Yes, they can register by providing proof of employment at the camp, project, or factory, provided the site falls within the registration office's jurisdiction.",
    },
    {
        "query": "What proof is required for divorce registration if someone lacks a standard administrative ID?",
        "reference": "They need to prove they work at a local camp, project, or factory, and confirm that the location is under the jurisdiction of that specific registration office.",
    },
]


def run_evaluation():
    samples = []

    for test in test_dataset:
        result = ask_rag(test["query"])

        rag_answer = result.get("answer")
        rag_contexts = result.get("contexts", [])

        sample = SingleTurnSample(
            user_input=test["query"],
            response=rag_answer,
            reference=test["reference"],
            retrieved_contexts=rag_contexts,
        )

        samples.append(sample)

        # print(rag_contexts)
        # print("-"*12)

    dataset = EvaluationDataset(samples=samples)
    evaluation_result = evaluate(
        dataset=dataset,
        metrics=[faithfulness, context_recall, context_precision, answer_relevancy],
        llm=evaluator_llm,
        embeddings=evaluator_embeddings
    )

    print(evaluation_result)


run_evaluation()
# def run_rag():
#     for test in test_dataset:
#         result = ask_rag(test["query"])
#         print(result["answer"])
#         print("-"*12)

# run_rag()
