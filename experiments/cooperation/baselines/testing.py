"""Offline integration fixtures. Never used by a production run."""
import hashlib
from pathlib import Path
import re
import time


def mock_embeddings(texts):
    import numpy as np
    result = []
    for text in texts:
        seed = int(hashlib.sha256(text.encode()).hexdigest()[:16], 16)
        vector = np.random.default_rng(seed).normal(size=384)
        vector /= np.linalg.norm(vector)
        result.append(vector.tolist())
    return result


def mock_completion(manifest_path, request, ordinal):
    messages = request["messages"]
    system = "\n".join(str(m["content"]) for m in messages if m["role"] == "system")
    if "NOVEL" in system and "code reviewer" in system:
        answer = "NOVEL\nOffline fixture: novelty judge transport is operational."
    elif "meta" in system.lower() and "recommend" in system.lower() and "<CODE>" not in system:
        answer = "Check measured failure cases and change one parameter at a time."
    else:
        source = (Path(manifest_path).parent / "initial.py").read_text()
        candidates = []
        for message in messages:
            if message["role"] == "user":
                candidates.extend(re.findall(r"```python\s*\n(.*?)```", message["content"], re.S))
        marked = [c for c in candidates if "EVOLVE-BLOCK-START" in c and "EVOLVE-BLOCK-END" in c]
        if marked:
            source = marked[-1].rstrip() + "\n"
        search = "import numpy as np" if "import numpy as np" in source else "import math"
        replace = search + f"\n# Offline integration fixture {ordinal}; not a learned policy."
        prefix = "<NAME>\noffline_fixture\n</NAME>\n<DESCRIPTION>\nTest the native pipeline.\n</DESCRIPTION>\n"
        last_user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        if "<CODE>" not in system and ("<<<<<<< SEARCH" in system or "SEARCH/REPLACE" in system or "<<<<<<< SEARCH" in last_user):
            answer = prefix + f"<DIFF>\n<<<<<<< SEARCH\n{search}\n=======\n{replace}\n>>>>>>> REPLACE\n</DIFF>"
        else:
            answer = prefix + "<CODE>\n```python\n" + source.replace(search, replace, 1) + "\n```\n</CODE>"
    return dict(id=f"mock-{ordinal}", object="chat.completion", created=int(time.time()),
                model=request.get("model", "mock"), choices=[dict(index=0, finish_reason="stop",
                message=dict(role="assistant", content=answer))],
                usage=dict(prompt_tokens=0, completion_tokens=0, total_tokens=0))
