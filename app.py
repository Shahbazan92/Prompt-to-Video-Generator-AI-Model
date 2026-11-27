"""
AI Text-to-Video Studio  (v2 - multi-source, with automatic fallback)
---------------------------------------------------------------------
Type a prompt -> get a short video. Three backends:

1. Free Spaces (auto-try all)  - public Hugging Face Spaces on free ZeroGPU, tried one after another.
2. Pollinations                 - gen.pollinations.ai video API (free sign-up key from enter.pollinations.ai).
3. HF Inference Providers       - fal-ai / replicate / novita (needs Hugging Face credits).
"""

import random
import time
from datetime import datetime
from urllib.parse import quote

import requests
import streamlit as st

st.set_page_config(page_title="AI Text-to-Video Studio", page_icon="🎬", layout="wide")

# ==========================================================================
# Backends (no Streamlit calls in this section)
# ==========================================================================
VIDEO_EXTS = (".mp4", ".webm", ".mov", ".mkv")


def _pname(param: dict) -> str:
    return (param.get("parameter_name") or param.get("label") or "").lower()


def find_video_path(obj):
    """Find a video file path inside any gradio result."""
    if isinstance(obj, str):
        return obj if obj.lower().endswith(VIDEO_EXTS) else None
    if isinstance(obj, dict):
        for key in ("video", "path", "value", "name", "url"):
            if key in obj:
                found = find_video_path(obj[key])
                if found:
                    return found
        for value in obj.values():
            found = find_video_path(value)
            if found:
                return found
        return None
    if isinstance(obj, (list, tuple)):
        for item in obj:
            found = find_video_path(item)
            if found:
                return found
    return None


def build_kwargs(params, prompt, negative, seed, duration):
    """Map our inputs onto a Space endpoint's parameters; other params keep the Space default."""
    kwargs, unfillable = {}, 0
    for p in params:
        pn = _pname(p)
        key = p.get("parameter_name") or p.get("label")
        has_default = p.get("parameter_has_default", False)
        if "negative" in pn:
            kwargs[key] = negative
        elif "enhance" in pn:
            if not has_default:
                unfillable += 1
        elif "prompt" in pn or pn in ("text", "description"):
            kwargs[key] = prompt
        elif "randomize" in pn:
            kwargs[key] = False
        elif "seed" in pn:
            kwargs[key] = int(seed)
        elif "duration" in pn:
            kwargs[key] = duration
        elif has_default:
            continue
        else:
            unfillable += 1
    return kwargs, unfillable


def pick_endpoint(info: dict, prompt="x", negative="", seed=0, duration=3):
    """Choose the most likely 'generate video' endpoint from client.view_api() output."""
    best = None
    for name, ep in (info.get("named_endpoints") or {}).items():
        params = ep.get("parameters", [])
        has_prompt = any(
            ("prompt" in _pname(p) and "negative" not in _pname(p) and "enhance" not in _pname(p))
            or _pname(p) in ("text", "description")
            for p in params
        )
        if not has_prompt:
            continue
        _, unfillable = build_kwargs(params, prompt, negative, seed, duration)
        if unfillable:
            continue
        low = name.lower()
        score = sum(k in low for k in ("generate", "video", "infer", "predict", "text"))
        if "image" in low and "text" not in low:
            score -= 2
        if best is None or score > best[0]:
            best = (score, name)
    if best is None:
        raise RuntimeError("No usable text-to-video endpoint found in this Space.")
    return best[1]


def _make_client(space_id, token):
    from gradio_client import Client

    token = token or None
    try:
        return Client(space_id, token=token, verbose=False)
    except TypeError:  # older gradio_client
        return Client(space_id, hf_token=token, verbose=False)


def generate_with_space(space_id, token, prompt, negative, seed, duration, on_status=None, timeout=420):
    """Returns (video_bytes, extension) from one Hugging Face Space."""
    client = _make_client(space_id, token)
    info = client.view_api(print_info=False, return_format="dict")
    api_name = pick_endpoint(info, prompt, negative, seed, duration)
    params = info["named_endpoints"][api_name]["parameters"]
    kwargs, _ = build_kwargs(params, prompt, negative, seed, duration)

    job = client.submit(api_name=api_name, **kwargs)
    start = time.time()
    while not job.done():
        if time.time() - start > timeout:
            try:
                job.cancel()
            except Exception:
                pass
            raise TimeoutError("timeout - the Space took too long")
        if on_status:
            try:
                rank = getattr(job.status(), "rank", None)
                on_status(f"in queue, position {rank + 1}" if rank is not None
                          else f"generating... {int(time.time() - start)}s")
            except Exception:
                on_status(f"generating... {int(time.time() - start)}s")
        time.sleep(2)

    path = find_video_path(job.result())
    if not path:
        raise RuntimeError("the Space finished but returned no video file")
    with open(path, "rb") as f:
        data = f.read()
    return data, "." + path.rsplit(".", 1)[-1].lower()


def _short(err: Exception) -> str:
    lines = str(err).strip().splitlines() or [type(err).__name__]
    return lines[0][:160]


def generate_with_spaces(space_ids, token, prompt, negative, seed, duration, on_status=None):
    """Try several free Spaces in order. Returns (bytes, ext, space_id_used)."""
    errors = []
    for i, sid in enumerate(space_ids, 1):
        label = f"Space {i}/{len(space_ids)} ({sid})"
        if on_status:
            on_status(f"{label}: connecting...")
        try:
            data, ext = generate_with_space(
                sid, token, prompt, negative, seed, duration,
                on_status=(lambda m, label=label: on_status(f"{label}: {m}")) if on_status else None,
            )
            return data, ext, sid
        except Exception as e:  # sleeping, quota, removed, timeout... -> try the next one
            errors.append(f"- {sid}: {_short(e)}")
    raise RuntimeError("All free Spaces failed right now:\n" + "\n".join(errors))


def parse_model_list(payload):
    """Pull model ids out of whatever JSON the models endpoint returns."""
    if isinstance(payload, dict):
        for key in ("data", "models", "video", "items"):
            if isinstance(payload.get(key), list):
                payload = payload[key]
                break
        else:
            payload = list(payload.keys())
    models = []
    for item in payload if isinstance(payload, list) else []:
        if isinstance(item, str):
            models.append(item)
        elif isinstance(item, dict):
            mid = item.get("id") or item.get("name") or item.get("model")
            if mid:
                models.append(str(mid))
    return models


def generate_with_pollinations(api_key, prompt, model, duration, aspect, seed, timeout=300):
    """gen.pollinations.ai video endpoint. Returns (bytes, '.mp4')."""
    params = {"duration": duration, "aspectRatio": aspect, "seed": seed}
    if model and model != "(default)":
        params["model"] = model
    resp = requests.get(
        f"https://gen.pollinations.ai/video/{quote(prompt)}",
        params=params,
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=timeout,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"Pollinations error {resp.status_code}: {resp.text[:300]}")
    if "video" not in resp.headers.get("content-type", "").lower() and len(resp.content) < 2000:
        raise RuntimeError(f"Pollinations did not return a video: {resp.text[:300]}")
    return resp.content, ".mp4"


def generate_with_provider(token, provider, model, prompt, negative, seed):
    """Hugging Face Inference Providers (credits needed). Returns video bytes."""
    from huggingface_hub import InferenceClient

    client = InferenceClient(provider=provider, api_key=token)
    kwargs = {"model": model, "seed": int(seed)}
    if negative.strip():
        kwargs["negative_prompt"] = negative.strip()
    try:
        return client.text_to_video(prompt, **kwargs)
    except TypeError:
        return client.text_to_video(prompt, model=model)


# ==========================================================================
# Streamlit UI
# ==========================================================================
B_SPACES = "Free Spaces (auto-try all)"
B_POLL = "Pollinations (free sign-up key)"
B_HF = "Hugging Face Providers (needs credits)"
BACKENDS = [B_SPACES, B_POLL, B_HF]

# Tried in this order. Free Spaces come and go - edit this list any time.
DEFAULT_SPACES = [
    "NitinBot001/Text_Image-to-Video",
    "Lightricks/ltx-2",
    "DeepRat/LTX-Video-ZeroGPU-Optimized",
]

PROVIDER_MODELS = {
    "LTX-Video": "Lightricks/LTX-Video",
    "Wan 2.1 (1.3B)": "Wan-AI/Wan2.1-T2V-1.3B",
    "HunyuanVideo": "tencent/HunyuanVideo",
    "Custom model ID...": "custom",
}
PROVIDERS = ["fal-ai", "replicate", "novita", "auto"]

STYLE_PRESETS = {
    "None": "",
    "Cinematic": "cinematic, film grain, dramatic lighting, shallow depth of field, 4k",
    "Anime": "anime style, vibrant colors, smooth animation",
    "Realistic": "photorealistic, natural lighting, highly detailed, realistic motion",
    "3D Animation": "3d animated, pixar style, soft lighting, smooth motion",
    "Fantasy": "epic fantasy, magical atmosphere, volumetric light",
    "Cyberpunk": "cyberpunk, neon lights, rainy futuristic city",
}
CAMERA_MOTION = {
    "Auto": "",
    "Static camera": "static camera",
    "Slow zoom in": "slow zoom in",
    "Slow zoom out": "slow zoom out",
    "Pan left": "camera pans left",
    "Pan right": "camera pans right",
    "Drone shot": "aerial drone shot, camera moving forward",
    "Tracking shot": "tracking shot following the subject",
}
DEFAULT_NEGATIVE = "worst quality, blurry, distorted, jittery, low resolution, watermark, text"
EXAMPLE_PROMPTS = [
    "A golden retriever running on a sunny beach, waves splashing",
    "A spaceship flying through a colorful nebula",
    "Rain falling on a neon-lit street in Tokyo at night",
    "A butterfly landing on a flower in slow motion",
]
MAX_HISTORY = 6

st.session_state.setdefault("history", [])
st.session_state.setdefault("prompt", "")


def secret(name: str) -> str:
    try:
        if name in st.secrets:
            return st.secrets[name]
    except Exception:
        pass
    return ""


@st.cache_data(ttl=3600, show_spinner=False)
def pollinations_video_models():
    try:
        r = requests.get("https://gen.pollinations.ai/video/models", timeout=15)
        r.raise_for_status()
        return parse_model_list(r.json())
    except Exception:
        return []


def friendly_error(err: Exception) -> str:
    msg = str(err)
    low = msg.lower()
    if "all free spaces failed" in low:
        return ("All the free Spaces are asleep, busy, or out of GPU quota right now. "
                "Add your Hugging Face token in the sidebar (gives you your own free quota), "
                "wait a few minutes, or switch to the Pollinations backend.")
    if "pollinations error 401" in low or "pollinations error 403" in low:
        return "Pollinations rejected the key. Check the key from enter.pollinations.ai."
    if "pollinations error 402" in low or "pollen" in low or "insufficient" in low:
        return "Your Pollinations account has no Pollen (credits) for this model. Try another model or earn/buy Pollen."
    if "402" in low or "payment" in low or "credit" in low:
        return "Not enough Hugging Face credits for this provider."
    if "401" in low or "unauthorized" in low:
        return "Invalid token. Check the key in the sidebar or secrets."
    if "timeout" in low or "too long" in low:
        return "The server took too long. Try a shorter duration or try again later."
    return f"Generation failed: {msg}"


def build_prompt(base: str, style: str, camera: str) -> str:
    parts = [base.strip()]
    if CAMERA_MOTION[camera]:
        parts.append(CAMERA_MOTION[camera])
    if STYLE_PRESETS[style]:
        parts.append(STYLE_PRESETS[style])
    return ", ".join(parts)


# ---------------- Sidebar ----------------
with st.sidebar:
    st.title("⚙️ Settings")
    backend = st.selectbox("Backend", BACKENDS)

    hf_token = secret("HF_TOKEN")
    poll_key = secret("POLLINATIONS_KEY")
    custom_space, model_id, provider, poll_model, aspect = "", None, None, "(default)", "16:9"

    if backend == B_SPACES:
        if hf_token:
            st.success("HF token loaded from secrets ✅")
        else:
            hf_token = st.text_input("Hugging Face token (recommended)", type="password",
                                     help="Free at huggingface.co/settings/tokens - gives you your own GPU quota.")
        custom_space = st.text_input("Extra Space ID (optional, tried first)", placeholder="owner/space-name")
        st.caption("Spaces tried in order:\n" + "\n".join(f"{i}. {s}" for i, s in enumerate(DEFAULT_SPACES, 1)))

    elif backend == B_POLL:
        if poll_key:
            st.success("Pollinations key loaded from secrets ✅")
        else:
            poll_key = st.text_input("Pollinations API key", type="password",
                                     help="Sign up free at enter.pollinations.ai")
        st.caption("[Get a key](https://enter.pollinations.ai)")
        models = pollinations_video_models()
        poll_model = st.selectbox("Video model", ["(default)"] + models) if models else \
            st.text_input("Video model (optional)", value="")
        aspect = st.selectbox("Aspect ratio", ["16:9", "9:16", "1:1"])

    else:
        if hf_token:
            st.success("HF token loaded from secrets ✅")
        else:
            hf_token = st.text_input("Hugging Face token", type="password")
        label = st.selectbox("Model", list(PROVIDER_MODELS.keys()))
        model_id = PROVIDER_MODELS[label]
        if model_id == "custom":
            model_id = st.text_input("Custom model ID", placeholder="owner/model-name")
        provider = st.selectbox("Provider", PROVIDERS)

    st.divider()
    style = st.selectbox("Style preset", list(STYLE_PRESETS.keys()))
    camera = st.selectbox("Camera motion", list(CAMERA_MOTION.keys()))
    duration = st.slider("Duration (seconds)", 2, 6, 3, help="Shorter = faster and more reliable.")
    with st.expander("Advanced"):
        random_seed = st.checkbox("Random seed", value=True)
        seed_value = st.number_input("Seed", 0, 2**31 - 1, 42, disabled=random_seed)
        negative = st.text_area("Negative prompt", value=DEFAULT_NEGATIVE, height=80)
    if st.button("🗑️ Clear history", use_container_width=True):
        st.session_state.history = []
        st.rerun()

# ---------------- Main ----------------
st.title("🎬 AI Text-to-Video Studio")
st.caption("Describe a scene and let AI turn it into a short video.")

st.write("**Try an example:**")
cols = st.columns(len(EXAMPLE_PROMPTS))
for col, ex in zip(cols, EXAMPLE_PROMPTS):
    if col.button(ex[:30] + "...", use_container_width=True, key=f"ex_{ex}"):
        st.session_state.prompt = ex

prompt = st.text_area("Your prompt", key="prompt", height=100,
                      placeholder="e.g. A fox running through a snowy forest at sunrise, cinematic")

if backend == B_SPACES:
    st.info("Free GPUs are shared: a video can take 1-5 minutes, and the app tries several Spaces if one is asleep.")

if st.button("🎥 Generate Video", type="primary", use_container_width=True):
    if not prompt.strip():
        st.warning("Please write a prompt first.")
    elif backend == B_POLL and not poll_key:
        st.error("Paste a Pollinations API key in the sidebar (free sign-up at enter.pollinations.ai).")
    elif backend == B_HF and not (hf_token and model_id):
        st.error("This backend needs a Hugging Face token, a model, and credits.")
    else:
        full_prompt = build_prompt(prompt, style, camera)
        seed = random.randint(0, 2**31 - 1) if random_seed else int(seed_value)
        status_box = st.empty()
        start = time.time()
        try:
            with st.spinner("Creating your video... this can take a few minutes."):
                if backend == B_SPACES:
                    ids = ([custom_space.strip()] if custom_space.strip() else []) + DEFAULT_SPACES
                    video, ext, used = generate_with_spaces(
                        ids, hf_token, full_prompt, negative, seed, duration,
                        on_status=lambda m: status_box.info(m))
                elif backend == B_POLL:
                    video, ext = generate_with_pollinations(
                        poll_key, full_prompt, poll_model, duration, aspect, seed)
                    used = f"Pollinations {poll_model}".strip()
                else:
                    video = generate_with_provider(hf_token, provider, model_id, full_prompt, negative, seed)
                    ext, used = ".mp4", f"{provider}: {model_id}"
            status_box.empty()

            item = {"bytes": video, "ext": ext, "prompt": prompt.strip(), "source": used,
                    "seed": seed, "time": datetime.now().strftime("%H:%M:%S")}
            st.session_state.history = ([item] + st.session_state.history)[:MAX_HISTORY]

            st.success(f"Video ready in {time.time() - start:.0f}s  ·  source: {used}")
            st.video(video)
            st.download_button("⬇️ Download video", data=video, file_name=f"ai_video_{seed}{ext}",
                               mime="video/mp4" if ext == ".mp4" else "video/webm",
                               key=f"dl_new_{seed}", use_container_width=True)
        except Exception as e:
            status_box.empty()
            st.error(friendly_error(e))
            with st.expander("Technical details (raw error)"):
                st.code(f"{type(e).__name__}: {e}")

if st.session_state.history:
    st.divider()
    st.subheader("🖼️ Recent videos")
    gal = st.columns(2)
    for n, item in enumerate(st.session_state.history):
        with gal[n % 2]:
            st.video(item["bytes"])
            st.caption(f"**{item['prompt'][:70]}**  \n{item['source']} · seed {item['seed']} · {item['time']}")
            c1, c2 = st.columns(2)
            c1.download_button("⬇️ Download", data=item["bytes"],
                               file_name=f"ai_video_{item['seed']}{item['ext']}",
                               mime="video/mp4" if item["ext"] == ".mp4" else "video/webm",
                               key=f"dl_hist_{n}_{item['seed']}", use_container_width=True)
            c2.button("♻️ Reuse prompt", key=f"reuse_{n}", use_container_width=True,
                      on_click=lambda p=item["prompt"]: st.session_state.update(prompt=p))

st.divider()
st.caption("Tip: describe the subject, action, setting and mood. Keep videos short for faster, more reliable results.")
