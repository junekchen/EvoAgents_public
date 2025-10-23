import os, json, asyncio, re
from typing import Any, Dict, List, Optional

def _tok(s: str) -> List[str]:
    return re.findall(r"[A-Za-z0-9]+", (s or "").lower())

class MemoryManager:
    def __init__(self, base_dir: str = "./memory"):
        self.base_dir = base_dir
        os.makedirs(base_dir, exist_ok=True)
        self.shared_path = os.path.join(base_dir, "_shared.json")
        self._lock = asyncio.Lock()

    def load_shared(self) -> Dict[str, Any]:
        if not os.path.exists(self.shared_path):
            return {"entities": [], "facts": [], "evidence": []}
        with open(self.shared_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def save_shared(self, shared: Dict[str, Any]):
        with open(self.shared_path, "w", encoding="utf-8") as f:
            json.dump(shared, f, indent=2, ensure_ascii=False)

    def build_shared_for_injection(self, query: Optional[str] = None,
                                   limit_entities=20, limit_facts=30, limit_evidence=8) -> Dict[str, Any]:
        shared = self.load_shared()
        if not query:
            return {
                "entities": shared.get("entities", [])[-limit_entities:],
                "facts": shared.get("facts", [])[-limit_facts:],
                "evidence": shared.get("evidence", [])[-limit_evidence:],
            }
        q = set(_tok(query))
        def score(t: str) -> int: return len(q & set(_tok(t)))
        ents = sorted(shared.get("entities", []), key=score, reverse=True)[:limit_entities]
        facts = sorted(shared.get("facts", []), key=score, reverse=True)[:limit_facts]
        def ev_score(ev: Dict[str, Any]) -> int:
            head = (ev.get("context_head") or "") + " " + str(ev.get("source") or "")
            return score(head)
        evid = sorted(shared.get("evidence", []), key=ev_score, reverse=True)[:limit_evidence]
        return {"entities": ents, "facts": facts, "evidence": evid}

    @staticmethod
    def _dedup_keep_order(seq: List[Any]) -> List[Any]:
        seen, out = set(), []
        for x in seq:
            key = json.dumps(x, ensure_ascii=False, sort_keys=True) if isinstance(x, (dict, list)) else str(x)
            if key not in seen:
                seen.add(key); out.append(x)
        return out

    async def apply_delta(self, memory_delta: Optional[Dict[str, Any]]):
        if not memory_delta or "shared" not in memory_delta: return
        async with self._lock:
            shared = self.load_shared()
            upd = memory_delta["shared"] or {}
            for k in ("entities", "facts", "evidence"):
                if k in upd:
                    shared[k] = self._dedup_keep_order((shared.get(k) or []) + list(upd[k]))
            shared["entities"] = shared["entities"][-128:]
            shared["facts"]    = shared["facts"][-256:]
            shared["evidence"] = shared["evidence"][-64:]
            self.save_shared(shared)
