from .retrieval import retriever
from .llm import generate_answer, judge_answer
from .knowledge_graph import extract_entities

def run_workflow(
    question: str,
    top_k: int = 5,
    chunks=None,
    owner_id=None,
    min_score: float = 0.0,
):
    trace=[]
    trace.append({"stage":"retrieve","status":"running"})
    chunks=retriever.search(question,top_k,chunks=chunks,owner_id=owner_id)
    trace[-1]["status"]="completed"
    eligible = [
        chunk for chunk in chunks
        if float(chunk.get("score", 1.0)) > 0.0
        and float(chunk.get("score", 1.0)) >= min_score
    ]
    trace.append({"stage":"generate","status":"running"})
    answer,mode=generate_answer(question,eligible,min_score)
    trace[-1]["status"]="completed"
    evidence="\n".join(c["text"] for c in eligible)
    trace.append({"stage":"judge","status":"running"})
    judge=judge_answer(question,answer,evidence)
    trace[-1]["status"]="completed"
    return {"question":question,"answer":answer,"sources":[{"source_id":f"S{i}","document_id":c.get("document_id"),"chunk_id":c.get("id"),"filename":c["filename"],"chunk_index":c["chunk_index"],"text":c["text"][:500],"score":c.get("score")} for i,c in enumerate(eligible,1)],
            "entities":extract_entities(evidence),"judge":judge,"generation_mode":mode,"trace":trace}
