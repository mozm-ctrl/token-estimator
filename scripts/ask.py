import base64, json, os, sys, urllib.request, urllib.error
#!/usr/bin/env python3
# 用法: ./scripts/ask.py [模型名]
# 然后输入文字回车；或把图片/视频文件拖进来回车。Ctrl+C 退出。
model = sys.argv[1] if len(sys.argv) > 1 else "claude-opus-5-5"
gw, key = os.environ.get("GATEWAY_URL", "").rstrip("/"), os.environ.get("GATEWAY_KEY", "")
est_url = os.environ.get("ESTIMATOR_URL", "http://localhost:8000").rstrip("/") + "/v1/tokens/estimate?official=false"
MIME = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg", "webp": "image/webp", "gif": "image/gif",
        "mp4": "video/mp4", "mov": "video/quicktime"}

def post(url, body, headers):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", **headers})
    try:
        return json.loads(urllib.request.urlopen(req, timeout=180).read())
    except urllib.error.HTTPError as e:
        try:
            return json.loads(e.read())
        except ValueError:
            return {"detail": f"HTTP {e.code}"}

def as_file(text):
    # 拖进终端的路径可能带引号或 "\ " 转义的空格
    p = text.strip().strip("'\"").replace("\\ ", " ")
    return p if os.path.isfile(p) else None

def build_content(text):
    path = as_file(text)
    if not path:
        return text, None
    ext = path.lower().rsplit(".", 1)[-1]
    mime = MIME.get(ext)
    if not mime:
        return None, f"不支持的文件类型: .{ext}（支持 {', '.join(MIME)}）"
    if mime.startswith("video/") and model.startswith("claude"):
        return None, "Claude 不支持视频，请换 Gemini 模型（例如 gemini-3.6-flash）测视频"
    data = base64.b64encode(open(path, "rb").read()).decode()
    if model.startswith("claude"):
        media = {"type": "image", "source": {"type": "base64", "media_type": mime, "data": data}}
    else:
        media = {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}}
    print(f"  (已读取文件 {os.path.basename(path)}，{os.path.getsize(path) // 1024} KB)")
    return [media, {"type": "text", "text": "描述一下"}], None

def real(body):
    if model.startswith("claude"):
        u = post(gw + "/v1/messages", body, {"x-api-key": key, "anthropic-version": "2023-06-01"}).get("usage")
        if not u:
            return None
        return (u.get("input_tokens") or 0) + (u.get("cache_read_input_tokens") or 0) + (u.get("cache_creation_input_tokens") or 0)
    u = post(gw + "/v1/chat/completions", body, {"Authorization": "Bearer " + key}).get("usage") or {}
    return u.get("prompt_tokens")

print(f"模型: {model}。输入文字，或把图片/视频文件拖进来，回车即可预估；Ctrl+C 退出。"
      + ("（已设置网关，会同时显示实际值）" if gw and key else ""))
while True:
    try:
        text = input("> ")
    except (EOFError, KeyboardInterrupt):
        print()
        break
    if not text.strip():
        continue
    content, err = build_content(text)
    if err:
        print("  " + err)
        continue
    body = {"model": model, "max_tokens": 1, "messages": [{"role": "user", "content": content}]}
    try:
        est = post(est_url, body, {})
    except urllib.error.URLError:
        print("  连不上估算服务（localhost:8000）。请在另一个终端里先运行 ./token-estimator，再回来重试。")
        continue
    if "input_tokens" not in est:
        print("  估算出错: " + str(est.get("detail", est)))
        continue
    line = f"  预估: {est['input_tokens']}   明细: 文本 {est['breakdown']['text']} / 图片 {est['breakdown']['image']} / 视频 {est['breakdown']['video']} / 开销 {est['breakdown']['overhead']}"
    if gw and key:
        try:
            r = real(body)
        except urllib.error.URLError as e:
            r = None
            print(f"  网关请求失败: {e}")
        if r:
            line += f"\n  网关实际: {r}   差: {est['input_tokens'] - r:+d} ({(est['input_tokens'] - r) / r * 100:+.1f}%)"
    print(line)
    for w in est.get("warnings") or []:
        print("  提示: " + w)
