import os
import json
import base64
import asyncio
import websockets
from datetime import datetime
from fastapi import FastAPI, WebSocket, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.websockets import WebSocketDisconnect

# Configuration
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')
VOICE = 'alloy'
SYSTEM_MESSAGE = (
    "You are a helpful and polite AI assistant named Clawd. "
    "You are speaking on the phone. Keep your responses concise and conversational. "
    "You can help with various tasks. "
    "Always be professional but friendly."
)
LOG_EVENT_TYPES = [
    'response.content.done', 'rate_limits.updated', 'response.done',
    'input_audio_buffer.committed', 'input_audio_buffer.speech_stopped',
    'input_audio_buffer.speech_started', 'session.created'
]

app = FastAPI()

if not OPENAI_API_KEY:
    raise ValueError('Missing the OPENAI_API_KEY environment variable.')

@app.get("/", response_class=JSONResponse)
async def index_page():
    return {"message": "Twilio Media Stream Server is running!"}

@app.api_route("/incoming-call", methods=["GET", "POST"])
async def handle_incoming_call(request: Request):
    """Handle incoming call and return TwiML response to connect to Media Stream."""
    # Extract instructions from the incoming request to pass them to the stream
    instructions = request.query_params.get("instructions", "")
    # Note: We are now passing instructions via <Parameter> tag, not URL
    
    stream_url = f"wss://{request.headers.get('host')}/media-stream"

    response = f"""
    <Response>
        <Say>Please wait while we connect you to Clawd.</Say>
        <Pause length="1"/>
        <Say>O.K. you are on the line!</Say>
        <Connect>
            <Stream url="{stream_url}">
                <Parameter name="instructions" value="{instructions}" />
            </Stream>
        </Connect>
        <Say>I'm sorry, but the AI agent is currently unavailable or the connection was lost. Please try again later.</Say>
    </Response>
    """
    return HTMLResponse(content=response, media_type="application/xml")

@app.websocket("/media-stream")
async def handle_media_stream(websocket: WebSocket):
    """Handle WebSocket connection between Twilio and OpenAI."""
    print("Client connected")
    await websocket.accept()

    async with websockets.connect(
        'wss://api.openai.com/v1/realtime?model=gpt-4o-realtime-preview',
        additional_headers={
            "Authorization": f"Bearer {OPENAI_API_KEY}",
            "OpenAI-Beta": "realtime=v1"
        }
    ) as openai_ws:
        # Default instructions if none provided
        current_instructions = SYSTEM_MESSAGE
        stream_sid = None
        
        # Log file path
        call_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = f"/home/clawd/Documents/voice-agent/logs/call_{call_id}.log"
        os.makedirs(os.path.dirname(log_file), exist_ok=True)

        def log_message(msg):
            with open(log_file, "a") as f:
                f.write(f"{datetime.now().isoformat()} - {msg}\n")

        async def initialize_session(instructions):
            await send_session_update(openai_ws, instructions)
            # EXPLICITLY seed the conversation
            seed_message = {
                "type": "conversation.item.create",
                "item": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": instructions}]
                }
            }
            await openai_ws.send(json.dumps(seed_message))
            await openai_ws.send(json.dumps({"type": "response.create"}))
            log_message(f"Session initialized with instructions: {instructions}")

        async def receive_from_twilio():
            """Receive audio data from Twilio and send it to the OpenAI Realtime API."""
            nonlocal stream_sid, current_instructions
            try:
                async for message in websocket.iter_text():
                    data = json.loads(message)
                    if data['event'] == 'media':
                        audio_append = {
                            "type": "input_audio_buffer.append",
                            "audio": data['media']['payload']
                        }
                        await openai_ws.send(json.dumps(audio_append))
                    elif data['event'] == 'start':
                        stream_sid = data['start']['streamSid']
                        print(f"Incoming stream has started {stream_sid}")
                        log_message(f"Stream started: {stream_sid}")
                        
                        # Extract custom parameters (instructions)
                        custom_params = data['start'].get('customParameters', {})
                        if 'instructions' in custom_params:
                            current_instructions = custom_params['instructions']
                            print(f"Received custom instructions: {current_instructions}")
                        
                        # Initialize session now that we have the instructions
                        await initialize_session(current_instructions)

            except WebSocketDisconnect:
                print("Client disconnected.")
                log_message("Client disconnected")
                if openai_ws.open:
                    await openai_ws.close()

        async def send_to_twilio():
            """Receive events from the OpenAI Realtime API, send audio back to Twilio."""
            nonlocal stream_sid
            try:
                async for openai_message in openai_ws:
                    response = json.loads(openai_message)
                    
                    # Logging transcripts
                    if response['type'] == 'response.audio_transcript.done':
                        transcript = response.get('transcript')
                        print(f"Agent: {transcript}")
                        log_message(f"Agent: {transcript}")
                    elif response['type'] == 'conversation.item.input_audio_transcription.completed':
                        transcript = response.get('transcript')
                        print(f"User: {transcript}")
                        log_message(f"User: {transcript}")
                    
                    # Handle interruption / truncation
                    if response['type'] == 'input_audio_buffer.speech_started':
                         # User started speaking, we should probably clear the agent's current output
                         # This is often handled automatically by OpenAI's 'server_vad' turn detection
                         # interrupting generation, but we can log it.
                         print("User started speaking (Interruption)")
                         log_message("User started speaking (Interruption)")
                         # Clear audio buffer on Twilio side to stop playback immediately
                         if stream_sid:
                             clear_msg = {
                                 "event": "clear",
                                 "streamSid": stream_sid
                             }
                             await websocket.send_json(clear_msg)
                             # Also tell OpenAI to cancel the current response if it's still generating
                             # (Though server_vad usually does this, an explicit cancel is safer)
                             await openai_ws.send(json.dumps({"type": "response.cancel"}))

                    if response.get('type') == 'response.audio.delta' and response.get('delta'):
                        # Audio from OpenAI
                        try:
                            audio_payload = base64.b64encode(base64.b64decode(response['delta'])).decode('utf-8')
                            audio_delta = {
                                "event": "media",
                                "streamSid": stream_sid,
                                "media": {
                                    "payload": audio_payload
                                }
                            }
                            await websocket.send_json(audio_delta)
                        except Exception as e:
                            print(f"Error processing audio data: {e}")
            except Exception as e:
                print(f"Error in send_to_twilio: {e}")

        await asyncio.gather(receive_from_twilio(), send_to_twilio())

async def send_session_update(openai_ws, instructions):
    """Send session update to OpenAI WebSocket."""
    session_update = {
        "type": "session.update",
        "session": {
            "turn_detection": {"type": "server_vad"},
            "input_audio_format": "g711_ulaw",
            "output_audio_format": "g711_ulaw",
            "voice": VOICE,
            "instructions": instructions,
            "modalities": ["text", "audio"],
            "temperature": 0.8,
        }
    }
    print('Sending session update:', json.dumps(session_update))
    await openai_ws.send(json.dumps(session_update))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=5050)
