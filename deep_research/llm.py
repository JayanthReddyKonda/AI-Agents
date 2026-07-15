import os
from dotenv import load_dotenv
from openai import AsyncOpenAI
from agents import OpenAIChatCompletionsModel

load_dotenv(override=True)
gemini_key = os.getenv("GEMINI_API_KEY")
gemini_base_url = os.getenv("GEMINI_BASE_URL")

client_gemini = AsyncOpenAI(base_url=gemini_base_url, api_key=gemini_key)
gemini_model = OpenAIChatCompletionsModel(model="gemini-3.1-flash-lite", openai_client=client_gemini)