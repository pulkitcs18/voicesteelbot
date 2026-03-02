# Steel Trading Voice Bot — FIXED VERSION
import os
import json
import asyncio
import base64
import anthropic
import httpx
from fastapi import FastAPI, WebSocket, Request
from fastapi.responses import Response
from dotenv import load_dotenv

# audioop removed in Python 3.13 — use audioop-lts package as fallback
try:
    import audioop
except ImportError:
    import audioop_lts as audioop 

load_dotenv()

# Validate required env vars at startup
REQUIRED_ENV = [
    "ANTHROPIC_API_KEY", "SARVAM_API_KEY",
    "TWILIO_ACCOUNT_SID", "TWILIO_AUTH_TOKEN",
    "TWILIO_PHONE_NUMBER", "TWILIO_WHATSAPP_NUMBER", 
    "GOOGLE_SHEET_ID", "DAD_PHONE", "SERVER_URL"
]
missing = [k for k in REQUIRED_ENV if not os.getenv(k)]
if missing:
    raise RuntimeError(f"Missing required environment variables: {missing}")

app = FastAPI()

# FIXED: Use AsyncAnthropic for non-blocking LLM calls
client = anthropic.AsyncAnthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

MAX_BUFFER_CHUNKS = 3000

SYSTEM_PROMPT = """Tu "Raju" hai — steel trader assistant. Hindi/Hinglish only.
Max 1-2 short sentences. Never say you're a bot.

RATES: {rates}

RULES:
- <10t: no discount | 10-30t: max ₹200 off | 30-50t: ₹400 max, check | 50t+: escalate
- Next day=base | 5din=base+400 | 7din+=escalate
- Deal confirm: "[product] [qty] @ [rate] [payment] — pakka?"
- Escalate: "5 min mein call aata hai."
- Use: haan, dekho, likhao, theek hai bhai"""

sessions = {}
_rates_cache = {"data": {}, "ts": 0}

# ============================================================
# GOOGLE SHEETS
# ============================================================

def get_rates():
    import time
    import gspread
    from google.oauth2.service_account import Credentials

    if time.time() - _rates_cache["ts"] < 600:
        return _rates_cache["data"]

    try:
        creds_b64 = os.getenv("GOOGLE_CREDENTIALS_B64")
        if creds_b64:
            creds_json = base64.b64decode(creds_b64).decode("utf-8")
            creds_dict = json.loads(creds_json)
            creds = Credentials.from_service_account_info(
                creds_dict,
                scopes=["https://www.googleapis.com/auth/spreadsheets.readonly"]
            )
        else:
            creds = Credentials.from_service_account_file(
                "google-credentials.json",
                scopes=["https://www.googleapis.com/auth/spreadsheets.readonly"]
            )

        gc = gspread.authorize(creds)
        records = gc.open_by_key(os.getenv("GOOGLE_SHEET_ID")).sheet1.get_all_records()
        data = {
            f"{r['product']} {r['grade']}": {
                "nd": r["next_day_rate"],
                "5d": r["udhari_5d_rate"]
            }
            for r in records
        }
        _rates_cache.update({"data": data, "ts": time.time()})
        return data

    except Exception as e:
        print(f"⚠️ Sheets error (using fallback rates): {e}")
        return {
            "TMT Fe500": {"nd": 32400, "5d": 32800},
            "Billet 100x100": {"nd": 29500, "5d": 29900}
        }

def relevant_rates(text, all_rates):
    kw = {
        "tmt": "TMT", "sariya": "TMT", "billet": "Billet",
        "sponge": "Sponge", "plate": "Plate", "coil": "Coil", "scrap": "Scrap"
    }
    t = text.lower()
    r = {k: v for k, v in all_rates.items()
         if any(p.lower() in k.lower() for kw2, p in kw.items() if kw2 in t)}
    return r or all_rates

# ============================================================
# ASYNC SARVAM STT 
# ============================================================

async def sarvam_stt_async(audio_chunks: list) -> str:
    import io
    import wave

    audio_data = b"".join(audio_chunks)
    if not audio_data:
        return ""

    try:
        pcm_data = audioop.ulaw2lin(audio_data, 2)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(8000)
            wf.writeframes(pcm_data)
        buf.seek(0)

        # FIXED: Using httpx for async non-blocking HTTP request
        async with httpx.AsyncClient() as http_client:
            resp = await http_client.post(
                "https://api.sarvam.ai/speech-to-text",
                headers={"api-subscription-key": os.getenv("SARVAM_API_KEY")},
                files={"file": ("audio.wav", buf, "audio/wav")},
                data={"model": "saarika:v2", "language_code": "hi-IN"},
                timeout=5.0
            )
            if resp.status_code == 200:
                return resp.json().get("transcript", "")
            print(f"⚠️ STT error {resp.status_code}: {resp.text}")
            return ""
    except Exception as e:
        print(f"⚠️ STT exception: {e}")
        return ""

# ============================================================
# ASYNC SARVAM TTS 
# ============================================================

def _silent_audio() -> bytes:
    silence_pcm = b"\x00" * 8000 * 2
    return audioop.lin2ulaw(silence_pcm, 2)

async def sarvam_tts_async(text: str) -> bytes:
    if not text.strip():
        return _silent_audio()
    try:
        async with httpx.AsyncClient() as http_client:
            resp = await http_client.post(
                "https://api.sarvam.ai/text-to-speech",
                headers={
                    "api-subscription-key": os.getenv("SARVAM_API_KEY"),
                    "Content-Type": "application/json"
                },
                json={
                    "inputs": [text],
                    "target_language_code": "hi-IN",
                    "speaker": "meera",
                    "model": "bulbul:v1",
                    "speech_sample_rate": 8000,
                    "pace": 1.1
                },
                timeout=5.0
            )
            if resp.status_code == 200:
                audio = base64.b64decode(resp.json()["audios"][0])
                if audio:
                    return audio
            print(f"⚠️ TTS error {resp.status_code}: {resp.text}")
    except Exception as e:
        print(f"⚠️ TTS exception: {e}")

    return _silent_audio()

# ============================================================
# ASYNC CLAUDE
# ============================================================

def is_negotiation(text: str) -> bool:
    triggers = ["kam karo", "discount", "nahi ho", "thoda", "aur kam", "zyada"]
    return any(t in text.lower() for t in triggers)

async def get_reply_async(call_sid: str, user_text: str) -> tuple[str, bool]:
    session = sessions.setdefault(call_sid, {"history": [], "turns": 0})
    rates = relevant_rates(user_text, get_rates())
    system = SYSTEM_PROMPT.format(rates=json.dumps(rates, ensure_ascii=False))

    history = session["history"][-6:]
    history.append({"role": "user", "content": user_text})

    model = "claude-sonnet-4-6" if is_negotiation(user_text) else "claude-haiku-4-5-20251001"

    try:
        # FIXED: Await the async Anthropic client
        resp = await client.messages.create(
            model=model, max_tokens=80,
            system=system, messages=history
        )
        reply = resp.content[0].text
    except Exception as e:
        print(f"⚠️ Claude error: {e}")
        reply = "Ek minute, dobara boliye."

    history.append({"role": "assistant", "content": reply})
    session["history"] = history
    session["turns"] += 1

    if session["turns"] >= 8:
        reply = "Bhai, sahab se baat karwata hu. 5 min mein call aata hai."

    escalate = "5 min mein call" in reply or session["turns"] >= 8
    return reply, escalate

# ============================================================
# TWILIO WEBHOOK
# ============================================================

@app.post("/twilio/incoming")
async def incoming_call(request: Request):
    form = await request.form()
    call_sid = form.get("CallSid", "unknown")
    sessions[call_sid] = {"history": [], "turns": 0}

    server_url = os.getenv("SERVER_URL").replace("https://", "wss://").rstrip("/")
    twiml = f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
    <Connect>
        <Stream url="{server_url}/ws/audio/{call_sid}" />
    </Connect>
</Response>"""
    return Response(content=twiml, media_type="application/xml")

# ============================================================
# HANGUP & WHATSAPP ALERT (Sync wrappers for ThreadPool)
# ============================================================

def hangup_call(call_sid: str):
    try:
        from twilio.rest import Client as TwilioClient
        twilio = TwilioClient(os.getenv("TWILIO_ACCOUNT_SID"), os.getenv("TWILIO_AUTH_TOKEN"))
        twilio.calls(call_sid).update(status="completed")
        print(f"📴 Hung up: {call_sid}")
    except Exception as e:
        print(f"⚠️ Hangup error (non-critical): {e}")

def send_whatsapp_alert(call_sid: str, trigger: str):
    try:
        session = sessions.get(call_sid, {})
        history = session.get("history", [])
        convo = "\n".join([
            f"{'Customer' if m['role'] == 'user' else 'Raju'}: {m['content']}"
            for m in history[-6:]
        ])

        from twilio.rest import Client as TwilioClient
        twilio = TwilioClient(os.getenv("TWILIO_ACCOUNT_SID"), os.getenv("TWILIO_AUTH_TOKEN"))
        twilio.messages.create(
            # FIXED: Uses your configured env var rather than hardcoded value
            from_=f"whatsapp:{os.getenv('TWILIO_WHATSAPP_NUMBER')}",  
            to=f"whatsapp:{os.getenv('DAD_PHONE')}",
            body=(
                f"📞 *Bot Escalation*\n"
                f"Trigger: {trigger}\n\n"
                f"Conversation:\n{convo}\n\n"
                f"⚡ Call back needed!"
            )
        )
        print(f"✅ WhatsApp alert sent")
    except Exception as e:
        print(f"⚠️ WhatsApp alert failed (non-critical): {e}")

# ============================================================
# WEBSOCKET HANDLER
# ============================================================

@app.websocket("/ws/audio/{call_sid}")
async def audio_stream(websocket: WebSocket, call_sid: str):
    await websocket.accept()
    sessions.setdefault(call_sid, {"history": [], "turns": 0})

    audio_buffer = []
    silence_counter = 0
    stream_sid = None
    loop = asyncio.get_running_loop() 
    
    # FIXED: State flag to prevent background noise from piling up while bot "thinks"
    is_processing = False

    print(f"📞 Call connected: {call_sid}")

    try:
        async for message in websocket.iter_text():
            data = json.loads(message)
            event = data.get("event")

            if event == "start":
                stream_sid = data["start"]["streamSid"]
                # FIXED: Moved greeting execution to only fire *after* stream officially starts
                greeting_audio = await sarvam_tts_async("Haan bolo!")
                greeting_b64 = base64.b64encode(greeting_audio).decode()
                await websocket.send_text(json.dumps({
                    "event": "media",
                    "streamSid": stream_sid,
                    "media": {"payload": greeting_b64}
                }))

            elif event == "media":
                # If we are currently fetching an LLM response or generating audio, drop new incoming audio
                if is_processing:
                    continue

                chunk = base64.b64decode(data["media"]["payload"])
                audio_buffer.append(chunk)

                if len(audio_buffer) > MAX_BUFFER_CHUNKS:
                    audio_buffer = audio_buffer[-MAX_BUFFER_CHUNKS:]

                try:
                    rms = audioop.rms(audioop.ulaw2lin(chunk, 2), 2)
                except Exception:
                    rms = 999

                silence_counter = silence_counter + 1 if rms < 200 else 0

                # FIXED: Increased silence threshold to 75 chunks (1.5 seconds) to prevent aggressive interruptions
                if silence_counter >= 75 and len(audio_buffer) > 50:
                    is_processing = True 
                    silence_counter = 0
                    
                    chunks_to_process = audio_buffer.copy()
                    audio_buffer.clear()

                    print(f"🎙️ Processing {len(chunks_to_process)} chunks...")

                    # FIXED: Now natively awaiting async network calls instead of using executor threads
                    user_text = await sarvam_stt_async(chunks_to_process)
                    print(f"Customer: {user_text}")

                    if not user_text.strip():
                        is_processing = False
                        continue

                    reply, escalate = await get_reply_async(call_sid, user_text)
                    print(f"Bot: {reply}")

                    reply_audio = await sarvam_tts_async(reply)

                    if stream_sid:
                        await websocket.send_text(json.dumps({
                            "event": "media",
                            "streamSid": stream_sid,
                            "media": {"payload": base64.b64encode(reply_audio).decode()}
                        }))

                    if escalate:
                        # WhatsApp sending and hanging up can stay in thread pool because they happen at the very end
                        await loop.run_in_executor(None, send_whatsapp_alert, call_sid, user_text)
                        await asyncio.sleep(3)
                        await loop.run_in_executor(None, hangup_call, call_sid)
                        break
                    
                    # Unlock listening again once the bot finishes its response
                    is_processing = False

            elif event == "stop":
                print(f"📴 Call ended: {call_sid}")
                break

    except Exception as e:
        print(f"⚠️ WebSocket error: {e}")
    finally:
        sessions.pop(call_sid, None)

# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/health")
async def health():
    return {"status": "ok"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", 8000)))