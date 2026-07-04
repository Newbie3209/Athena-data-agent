import asyncio
from dotenv import load_dotenv
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from tools import load_csv
from agent import root_agent

load_dotenv()

APP_NAME = "athena"
USER_ID = "user1"
SESSION_ID = "session1"


async def main():
    load_csv("titanic.csv")

    session_service = InMemorySessionService()
    await session_service.create_session(
        app_name=APP_NAME, user_id=USER_ID, session_id=SESSION_ID
    )
    runner = Runner(
        agent=root_agent, app_name=APP_NAME, session_service=session_service
    )

    prompt = "Analyze this dataset and tell me the most interesting findings."
    message = types.Content(role="user", parts=[types.Part(text=prompt)])

    try:
        async for event in runner.run_async(
            user_id=USER_ID, session_id=SESSION_ID, new_message=message
        ):
            if event.content and event.content.parts:
                for part in event.content.parts:
                    if part.function_call:
                        print(f"\n[TOOL CALL] {part.function_call.name}")
                        args = dict(part.function_call.args)
                        if "code" in args:
                            print(f"  code:\n{args['code']}")
                    elif part.function_response:
                        resp = part.function_response.response
                        out = resp.get("output") or resp.get("error_message") or "(profile returned)"
                        print(f"[RESULT] {str(out)[:400]}")
                    elif part.text and part.text.strip():
                        print(f"\n[ATHENA] {part.text}")
    except Exception as e:
        print(f"\n[RUN ERROR] {type(e).__name__}: {e}")

if __name__ == "__main__":
    asyncio.run(main())