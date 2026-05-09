from fastapi import WebSocket


active_ws: list[WebSocket] = []


async def broadcast(incident: dict):
    dead = []
    for ws in active_ws:
        try:
            await ws.send_json(incident)
        except Exception:
            dead.append(ws)
    for ws in dead:
        active_ws.remove(ws)
