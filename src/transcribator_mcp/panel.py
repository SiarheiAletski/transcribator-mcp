import json
import os
import secrets
import shutil
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import psutil

from . import activity, cache, transcribe
from .cache import log
from .errors import TranscribatorError

DEFAULT_PORT = 8765
TOKEN = secrets.token_urlsafe(24)
HASH_DIR_LENGTH = 20


def _mb(value):
    return round(value / (1024 * 1024), 1)


def collect_status():
    root = cache.cache_root()
    videos = []
    videos_dir = root / "videos"
    if videos_dir.exists():
        for item in sorted(videos_dir.iterdir()):
            if not item.is_dir():
                continue
            meta = cache.load_json(item / "meta.json") or {}
            frames = root / "frames" / item.name
            clips = sum(cache.dir_size(c) for c in (root / "clips").glob(f"{item.name[:12]}-*")) if (root / "clips").exists() else 0
            videos.append({
                "id": item.name,
                "name": meta.get("name", "(unknown file)"),
                "path": meta.get("path"),
                "last_used": meta.get("last_used"),
                "mb": _mb(cache.dir_size(item) + cache.dir_size(frames) + clips),
                "transcripts": len(list(item.glob("transcript-*.json"))),
                "frames": len(list(frames.glob("*/*"))) if frames.exists() else 0,
            })
    models = []
    models_dir = root / "models"
    if models_dir.exists():
        for item in sorted(models_dir.iterdir()):
            if item.is_dir() and item.name.startswith("models--"):
                models.append({"id": item.name, "name": item.name.split("--", 2)[-1].replace("--", "/"), "mb": _mb(cache.dir_size(item))})
    process = psutil.Process()
    memory = psutil.virtual_memory()
    return {
        "cache_dir": str(root),
        "model": transcribe.status(),
        "activity": activity.snapshot(),
        "process_rss_mb": _mb(process.memory_info().rss),
        "system": {"available_mb": _mb(memory.available), "total_mb": _mb(memory.total)},
        "totals_mb": {
            "videos": _mb(cache.dir_size(videos_dir)),
            "frames": _mb(cache.dir_size(root / "frames")),
            "clips": _mb(cache.dir_size(root / "clips")),
            "models": _mb(cache.dir_size(models_dir)),
        },
        "videos": videos,
        "models": models,
        "now": time.time(),
    }


def _remove(path):
    path = Path(path)
    if path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
    elif path.exists():
        path.unlink()


def clear_cache(scope, target=None):
    root = cache.cache_root()
    if scope == "video":
        if not target or not target.isalnum() or len(target) != HASH_DIR_LENGTH:
            raise TranscribatorError("Invalid video id")
        _remove(root / "videos" / target)
        _remove(root / "frames" / target)
        for clip in (root / "clips").glob(f"{target[:12]}-*"):
            _remove(clip)
    elif scope in ("frames", "clips"):
        _remove(root / scope)
    elif scope == "all-videos":
        for name in ("videos", "frames", "clips"):
            _remove(root / name)
    elif scope == "model":
        if not target or not target.startswith("models--") or "/" in target or "\\" in target or ".." in target:
            raise TranscribatorError("Invalid model id")
        transcribe.unload_models()
        _remove(root / "models" / target)
    else:
        raise TranscribatorError(f"Unknown scope '{scope}'")


class Handler(BaseHTTPRequestHandler):
    server_version = "transcribator-panel"

    def log_message(self, format, *args):
        pass

    def _host_ok(self):
        host = (self.headers.get("Host") or "").split(":")[0]
        return host in ("127.0.0.1", "localhost", "[::1]")

    def _send(self, code, body, content_type="application/json; charset=utf-8"):
        data = body if isinstance(body, bytes) else body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if not self._host_ok():
            return self._send(403, '{"error":"forbidden host"}')
        if self.path == "/":
            return self._send(200, PAGE.replace("__TOKEN__", TOKEN), "text/html; charset=utf-8")
        if self.path == "/api/status":
            return self._send(200, json.dumps(collect_status(), ensure_ascii=False))
        self._send(404, '{"error":"not found"}')

    def do_POST(self):
        if not self._host_ok() or self.headers.get("X-Panel-Token") != TOKEN:
            return self._send(403, '{"error":"forbidden"}')
        length = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
        except ValueError:
            return self._send(400, '{"error":"invalid json"}')
        try:
            if self.path == "/api/unload":
                result = {"unloaded": transcribe.unload_models()}
            elif self.path == "/api/clear":
                clear_cache(body.get("scope"), body.get("target"))
                result = {"ok": True}
            else:
                return self._send(404, '{"error":"not found"}')
        except TranscribatorError as error:
            return self._send(400, json.dumps({"error": str(error)}))
        self._send(200, json.dumps(result))


def start():
    requested = os.environ.get("TRANSCRIBATOR_PANEL_PORT", "").strip()
    port = int(requested) if requested.isdigit() else DEFAULT_PORT
    server = None
    for candidate in (port, 0):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", candidate), Handler)
            break
        except OSError:
            continue
    if server is None:
        log("Control panel could not bind a local port; continuing without it")
        return None
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    log(f"Control panel: http://127.0.0.1:{server.server_address[1]}/")
    return server


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>transcribator-mcp</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
body{font:14px system-ui,sans-serif;margin:0;background:#f6f6f4;color:#222}
header{padding:14px 24px;background:#222;color:#fff;font-size:16px}
main{max-width:980px;margin:0 auto;padding:20px}
section{background:#fff;border:1px solid #ddd;border-radius:8px;padding:14px 18px;margin-bottom:16px}
h2{margin:0 0 10px;font-size:15px}
table{width:100%;border-collapse:collapse}th,td{text-align:left;padding:6px 8px;border-bottom:1px solid #eee;vertical-align:top}
button{padding:5px 12px;border:1px solid #888;border-radius:5px;background:#fff;cursor:pointer}
button:hover{background:#eee}button.danger{border-color:#b33;color:#b33}
.muted{color:#777}.pill{display:inline-block;padding:2px 8px;border-radius:10px;background:#e6f2e6}.pill.off{background:#eee}.pill.busy{background:#fde9c8}
.row{display:flex;gap:16px;flex-wrap:wrap}.row>div{flex:1;min-width:180px}.big{font-size:20px}
#msg{position:fixed;bottom:16px;right:16px;background:#222;color:#fff;padding:8px 14px;border-radius:6px;display:none}
.bar{height:10px;background:#e6e6e6;border-radius:5px;overflow:hidden;margin:6px 0 2px}.bar>div{height:100%;background:#3b7dd8;transition:width .4s}.op{padding:8px 0;border-bottom:1px solid #eee}.err{color:#b33}
</style></head><body>
<header>transcribator-mcp control panel</header>
<main>
<section><h2>Current operations</h2><div id="ops"></div></section>
<section><h2>Whisper model</h2><div id="model"></div></section>
<section><h2>Memory</h2><div class="row" id="memory"></div></section>
<section><h2>Cache <span class="muted" id="cachedir"></span></h2><div class="row" id="totals"></div>
<p><button onclick="clearCache('frames')">Clear all frames</button> <button onclick="clearCache('clips')">Clear all clips</button>
<button class="danger" onclick="clearCache('all-videos')">Clear all videos data</button></p></section>
<section><h2>Processed videos</h2><table id="videos"></table></section>
<section><h2>Downloaded models</h2><table id="models"></table></section>
</main><div id="msg"></div>
<script>
const TOKEN="__TOKEN__";
const $=id=>document.getElementById(id);
const esc=s=>String(s??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const gb=mb=>(mb/1024).toFixed(1)+" GB";
function toast(t){const m=$("msg");m.textContent=t;m.style.display="block";setTimeout(()=>m.style.display="none",2500)}
async function post(path,body){const r=await fetch(path,{method:"POST",headers:{"X-Panel-Token":TOKEN,"Content-Type":"application/json"},body:JSON.stringify(body||{})});const j=await r.json();if(!r.ok)throw new Error(j.error||r.status);return j}
async function unload(){try{const j=await post("/api/unload");toast(j.unloaded?"Model unloaded":"Nothing to unload (or busy)");load()}catch(e){toast(e.message)}}
async function clearCache(scope,target){if(!confirm("Delete cached data ("+scope+(target?": "+target:"")+")? This cannot be undone."))return;try{await post("/api/clear",{scope,target});toast("Done");load()}catch(e){toast(e.message)}}
function render(s){
 const m=s.model,loaded=m.loaded[0];
 let eta="";if(m.unload_at){const sec=Math.max(0,Math.round(m.unload_at-s.now));eta=" — unloads automatically in "+Math.floor(sec/60)+"m "+(sec%60)+"s"}
 $("model").innerHTML=loaded?`<span class="pill ${m.busy?"busy":""}">${m.busy?"working":"loaded"}</span> <b>${esc(loaded.name)}</b> (${esc(loaded.device)}, ${esc(loaded.compute_type)})${loaded.estimated_bytes?" ≈ "+(loaded.estimated_bytes/1073741824).toFixed(1)+" GB":""}${eta} <button onclick="unload()">Unload now</button>`:`<span class="pill off">not loaded</span> <span class="muted">idle unload after ${m.idle_seconds}s</span>`;
 $("memory").innerHTML=`<div><div class="muted">Server process</div><div class="big">${gb(s.process_rss_mb)}</div></div><div><div class="muted">System available</div><div class="big">${gb(s.system.available_mb)}</div></div><div><div class="muted">System total</div><div class="big">${gb(s.system.total_mb)}</div></div>`;
 const fmt=t=>t==null?"":(t>=60?Math.floor(t/60)+"m "+Math.round(t%60)+"s":Math.round(t)+"s");
 const act=s.activity;
 $("ops").innerHTML=(act.active.length?act.active.map(o=>`<div class="op"><b>${esc(o.tool)}</b> <span class="muted">${esc(o.video)}</span><div class="bar"><div style="width:${o.percent}%"></div></div><span>${o.percent}% — ${esc(o.message)}</span> <span class="muted">elapsed ${fmt(o.elapsed)}${o.eta!=null?", about "+fmt(o.eta)+" left":""}</span></div>`).join(""):'<span class="muted">No operation running</span>')+(act.recent.length?'<table style="margin-top:10px"><tr><th>Recent</th><th>Video</th><th>Took</th><th>Result</th></tr>'+act.recent.map(r=>`<tr><td>${esc(r.tool)}</td><td>${esc(r.video)}</td><td>${fmt(r.seconds)}</td><td class="${r.error?"err":""}">${r.error?esc(r.error):"ok"}</td></tr>`).join("")+"</table>":"");
 $("cachedir").textContent=s.cache_dir;
 $("totals").innerHTML=Object.entries(s.totals_mb).map(([k,v])=>`<div><div class="muted">${k}</div><div class="big">${v>=1024?gb(v):v+" MB"}</div></div>`).join("");
 $("videos").innerHTML="<tr><th>Video</th><th>Size</th><th>Transcripts</th><th>Frames</th><th>Last used</th><th></th></tr>"+(s.videos.length?s.videos.map(v=>`<tr><td title="${esc(v.path)}">${esc(v.name)}</td><td>${v.mb} MB</td><td>${v.transcripts}</td><td>${v.frames}</td><td>${v.last_used?new Date(v.last_used*1000).toLocaleString():""}</td><td><button onclick="clearCache('video','${esc(v.id)}')">Delete</button></td></tr>`).join(""):'<tr><td colspan="6" class="muted">Nothing cached yet</td></tr>');
 $("models").innerHTML="<tr><th>Model</th><th>Size</th><th></th></tr>"+(s.models.length?s.models.map(x=>`<tr><td>${esc(x.name)}</td><td>${x.mb} MB</td><td><button class="danger" onclick="clearCache('model','${esc(x.id)}')">Delete</button></td></tr>`).join(""):'<tr><td colspan="3" class="muted">No models downloaded</td></tr>');
}
async function load(){try{render(await (await fetch("/api/status")).json())}catch(e){}}
load();setInterval(load,1000);
</script></body></html>
"""
