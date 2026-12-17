"""The quote check behind brain area explanations (ADR 0012). No network."""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
from area_text import quote_in, verify

for c in json.loads((ROOT / "tests" / "fixtures" / "quotes.json").read_text(encoding="utf-8")):
    assert quote_in(c["quote"], c["passage"]) is c["ok"], c["why"]
src = {"s": {"passage": "one two three four five six seven eight nine"}}
good = {"text": "t", "side": "both", "source": "s", "quote": "one two three four five six seven eight"}
assert verify([good], src) == [good | {"status": "pending"}]
assert verify([good | {"status": "approved"}], src)[0]["status"] == "pending", "a model cannot approve its own claim"
for bad in [good | {"source": "x"}, good | {"side": "up"}, good | {"quote": 3}, "not a dict"]:
    assert verify([bad], src) == [], bad
from area_text import open_license
assert open_license("cc by", []) == "cc by"
assert open_license(None, ["http://creativecommons.org/licenses/by/4.0/"]) == "cc by"
assert open_license(None, ["https://creativecommons.org/publicdomain/zero/1.0/"]) == "cc0"
for u in ["https://creativecommons.org/licenses/by-nc/4.0/", "https://creativecommons.org/licenses/by-sa/4.0/", "https://www.elsevier.com/tdm/userlicense/1.0/"]:
    assert open_license(None, [u]) is None, u
print("ok")
