"""Execute a pinned upstream run and its validation-only final selection."""
import os
from pathlib import Path

from baselines import ROOT
from baselines.evaluation import evaluate, finalize
from baselines.gateway import Gateway
from baselines.protocol import verify
from baselines.storage import atomic, lock, now, read


def execute(manifest_path, *, resume=False, mock=False):
    manifest_path = Path(manifest_path).resolve()
    output = manifest_path.parent
    with lock(output / "run.lock", blocking=False):
        manifest = verify(manifest_path)
        if mock and not manifest["task"]["smoke"]:
            raise ValueError("Mock LLM is only permitted for smoke checks")
        identity = output / "execution_mode.json"
        if identity.exists() and read(identity)["mock"] != mock:
            raise ValueError("Cannot mix mock and real generations")
        if (output / "status.json").exists() and not resume:
            raise ValueError("Run already started; use --resume")
        atomic(identity, {"mock": mock})
        os.environ["PYTHONPATH"] = str(ROOT)
        os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ[key] = "1"
        atomic(output / "status.json", dict(status="running", updated_at=now()))
        try:
            initial = evaluate(manifest_path, output / "initial.py")
            if initial["metrics"]["validity"] != 1:
                raise RuntimeError("Initial program failed: " + initial["feedback"])
            if not (output / "search_complete.json").exists():
                from baselines import engines
                with Gateway(manifest_path, embedding=manifest["algorithm"] == "shinkaevolve", mock=mock) as gateway:
                    progress = getattr(engines, manifest["algorithm"])(manifest_path, gateway, resume)
                if not progress.get("complete") or progress["slots_attempted"] != manifest["iterations"]:
                    raise RuntimeError("Upstream search did not complete the frozen proposal budget")
                atomic(output / "search_complete.json", dict(at=now(), **progress))
            result = finalize(manifest_path)
            atomic(output / "status.json", dict(status="complete", updated_at=now()))
            return result
        except BaseException as exc:
            atomic(output / "status.json", dict(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                   error=f"{type(exc).__name__}: {exc}", updated_at=now()))
            raise
