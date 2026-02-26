from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from openai import OpenAI
import os
from dotenv import load_dotenv
import json
from fastapi.middleware.cors import CORSMiddleware

load_dotenv()

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # allow everything
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url="https://aipipe.org/openai/v1"
)

# -------- Request Model --------
class CommentRequest(BaseModel):
    comment: str

# -------- Response Model --------
class SentimentResponse(BaseModel):
    sentiment: str
    rating: int


@app.post("/comment", response_model=SentimentResponse)
async def analyze_comment(data: CommentRequest):

    if not data.comment.strip():
        raise HTTPException(status_code=400, detail="Comment cannot be empty")

    try:
        completion = client.chat.completions.create(
            model="gpt-4.1-mini",
            messages=[
                {
                    "role": "system",
                    "content": """
You are a sentiment analysis API.

You MUST respond ONLY in valid JSON format:

{
  "sentiment": "positive | negative | neutral",
  "rating": 1-5
}

Rules:
5 = highly positive
4 = positive
3 = neutral
2 = negative
1 = highly negative

No explanations.
Only JSON.
"""
                },
                {
                    "role": "user",
                    "content": data.comment
                }
            ],
            temperature=0
        )

        content = completion.choices[0].message.content

        # Convert string JSON to Python dict
        result = json.loads(content)

        return result

    except json.JSONDecodeError:
        raise HTTPException(status_code=500, detail="Invalid JSON returned by model")

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LLM API Error: {str(e)}")