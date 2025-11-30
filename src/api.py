import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import pipeline
import torch
import os
import json
import httpx
from dotenv import load_dotenv
from typing import Optional

load_dotenv()

SCORER_MODEL_ID_TASK1 = "diminch/ielts-task1-grader-ai-v2"
SCORER_MODEL_ID_TASK2 = "diminch/ielts-grader-ai-v2"

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
print(f"Starting API on: {DEVICE}")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_API_URL = "https://api.openai.com/v1/chat/completions"

if not OPENAI_API_KEY:
    print("WARNING: Cannot find OPENAI_API_KEY in .env file")

pipelines = {}

def load_model(task_name, model_id):
    try:
        print(f"Installing model for {task_name}: {model_id}...")
        pipelines[task_name] = pipeline(
            "text-classification", 
            model=model_id, 
            tokenizer=model_id,
            device=DEVICE, 
            return_all_scores=True
        )
        print(f"Done installing {task_name}!")
    except Exception as e:
        print(f"Failed to installing {task_name}: {e}")
        pipelines[task_name] = None

load_model("task1", SCORER_MODEL_ID_TASK1)
load_model("task2", SCORER_MODEL_ID_TASK2)

class EssayRequest(BaseModel):
    task_type: int = Field(..., description="1 = 1, 2 = 2")
    prompt: str
    essay: str
    image_url: Optional[str] = Field(None, description="Link chart (compulsory for Task 1)")

class CriteriaScores(BaseModel):
    taskResponse: float
    coherenceCohesion: float
    lexicalResource: float
    grammaticalRange: float

class ShortFeedback(BaseModel):
    taskResponse: str
    coherenceCohesion: str
    lexicalResource: str
    grammaticalRange: str

class FinalResponse(BaseModel):
    overallScore: float
    imageDescription: Optional[str] = None
    criteriaScores: CriteriaScores
    shortFeedback: ShortFeedback
    detailedFeedback: str

def round_to_half(score: float) -> float:
    return round(score * 2) / 2

async def analyze_chart_image(image_url: str, prompt_text: str) -> str:
    """Analyzing picture using GPT-4o (Vision)"""
    if not image_url:
        return "No image provided."
    
    print("Analyzing picture by Vision AI...")
    headers = { "Authorization": f"Bearer {OPENAI_API_KEY}", "Content-Type": "application/json" }
    
    vision_prompt = f"""
    Act as a data analyst. Describe this IELTS Writing Task 1 image in detail. 
    Focus strictly on the main trends, comparisons, and specific data points mentioned in the prompt: "{prompt_text}".
    Output a factual description paragraph representing the 'Ground Truth' of the image. Do not interpret or give opinions.
    """
    
    payload = {
        "model": "gpt-4o",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": vision_prompt},
                    {"type": "image_url", "image_url": {"url": image_url}}
                ]
            }
        ],
        "max_tokens": 500
    }
    
    async with httpx.AsyncClient(timeout=60.0) as client:
        try:
            resp = await client.post(OPENAI_API_URL, headers=headers, json=payload)
            resp.raise_for_status()
            description = resp.json()['choices'][0]['message']['content']
            print("Complete picture analyzation.")
            return description
        except Exception as e:
            print(f"Vision AI Error: {e}")
            return "Could not analyze image."

async def generate_feedback(prompt: str, essay: str, scores: CriteriaScores, task_type: int, img_desc: str = "") -> dict:
    """Provide detailed feedback with GPT-4o-mini"""
    print("Generating feedback...")
    scores_dict = scores.model_dump()
    
    context_info = ""
    if task_type == 1:
        context_info = f"IMAGE GROUND TRUTH: {img_desc}\n(Check if the student accurately reported this data)"
    
    criterion_1_name = "Task Achievement" if task_type == 1 else "Task Response"

    system_prompt = f"""
    You are a strict, expert and experienced IELTS Examiner.
    
    TASK INFO:
    - Type: Task {task_type}
    - Prompt: "{prompt}"
    {context_info}
    
    STUDENT ESSAY:
    "{essay}"
    
    SCORES GIVEN (0-9):
    {json.dumps(scores_dict)}
    
    YOUR GOAL:
    Provide a deeply analytical and educational feedback JSON.
    
    INSTRUCTIONS FOR 'detailedFeedback':
    The 'detailedFeedback' field MUST be a long Markdown string structured as follows:
    
    1. **General Overview**: A brief summary of why the essay got this band score.
    2. **Strengths & Weaknesses**: Bullet points highlighting what was done well and what was missing.
    3. **Specific Corrections (CRITICAL)**:
       - Identify 3-4 specific errors (grammar, vocab, or data accuracy).
       - For each error, show the "Original Text" -> "Correction" -> "Explanation".
       - Example: *Original: "The data shows an increase." -> Better: "The data illustrates a significant upward trend." (Explanation: Use more precise academic vocabulary).*
    4. **Actionable Advice**: Give 2-3 concrete steps the student should take to improve their score next time.
    
    Output JSON format:
    {{
        "shortFeedback": {{ 
            "{criterion_1_name}": "Brief comment...", 
            "Coherence and Cohesion": "Brief comment...", 
            "Lexical Resource": "Brief comment...", 
            "Grammatical Range and Accuracy": "Brief comment..." 
        }},
        "detailedFeedback": "MARKDOWN STRING HERE..."
    }}
    """
    
    payload = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "system", "content": system_prompt}],
        "response_format": {"type": "json_object"}
    }
    
    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(OPENAI_API_URL, 
                                 headers={"Authorization": f"Bearer {OPENAI_API_KEY}"}, 
                                 json=payload)
        return json.loads(resp.json()['choices'][0]['message']['content'])


app = FastAPI(
    title="IELTS Grader AI API (Version 6.1)",
    description="Hệ thống chấm điểm IELTS tích hợp Vision AI (Task 1) & NLP (Task 2)"
)

@app.post("/grade", response_model=FinalResponse)
async def grade_essay(request: EssayRequest):
    model = pipelines.get(f"task{request.task_type}")
    if not model:
        raise HTTPException(500, f"Model for Task {request.task_type} is not ready.")

    final_input_text = ""
    image_desc = ""
    
    if request.task_type == 1:
        if not request.image_url:
            raise HTTPException(400, "Task 1 required 'image_url'.")
        
        image_desc = await analyze_chart_image(request.image_url, request.prompt)
        
        final_input_text = f"PROMPT: {request.prompt}\n\nIMAGE CONTEXT: {image_desc} [SEP] {request.essay}"
    else:
        final_input_text = f"{request.prompt} [SEP] {request.essay}"

    try:
        results = model(final_input_text, truncation=True, max_length=512)[0]
        raw_scores = {item['label']: item['score'] for item in results}
        
        def r(x): return round(x * 2) / 2
        
        criteria = CriteriaScores(
            taskResponse=r(raw_scores.get('LABEL_0', 1.0)),
            coherenceCohesion=r(raw_scores.get('LABEL_1', 1.0)),
            lexicalResource=r(raw_scores.get('LABEL_2', 1.0)),
            grammaticalRange=r(raw_scores.get('LABEL_3', 1.0))
        )
        
        overall = r((criteria.taskResponse + criteria.coherenceCohesion + 
                     criteria.lexicalResource + criteria.grammaticalRange) / 4)

        feedback_json = await generate_feedback(request.prompt, request.essay, criteria, request.task_type, image_desc)

        sf = feedback_json.get("shortFeedback", {})
        tr_feedback = sf.get("Task Response") or sf.get("Task Achievement") or "No feedback"

        return FinalResponse(
            overallScore=overall,
            imageDescription=image_desc if request.task_type == 1 else None,
            criteriaScores=criteria,
            shortFeedback=ShortFeedback(
                taskResponse=tr_feedback,
                coherenceCohesion=sf.get("Coherence and Cohesion", "No feedback"),
                lexicalResource=sf.get("Lexical Resource", "No feedback"),
                grammaticalRange=sf.get("Grammatical Range and Accuracy", "No feedback")
            ),
            detailedFeedback=feedback_json.get("detailedFeedback", "Cannot generate deatiled feedback.")
        )

    except Exception as e:
        print(f"Error: {e}")
        raise HTTPException(500, detail=str(e))

@app.get("/")
def read_root():
    return {"message": "IELTS Grader AI API (Version 6.1) is RUNNING!"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)