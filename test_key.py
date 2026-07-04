from dotenv import load_dotenv
from google import genai

load_dotenv()  # reads GOOGLE_API_KEY from .env

client = genai.Client()
resp = client.models.generate_content(
    model="gemini-2.5-flash",
    contents="Reply in one short sentence to confirm you're working."
)
print(resp.text)