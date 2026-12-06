# Reading memory: save what was read, find it again, answer (local model faked)
import datetime as dt

import pytest

from core import reading_memory as M

NOW = dt.datetime(2026, 12, 6, 15, 0)


@pytest.fixture
def mem(tmp_path, monkeypatch):
    M.set_data_dir(str(tmp_path / "data"))
    monkeypatch.setattr(M, "ENABLED", True)
    monkeypatch.setattr(M, "_ollama_ready", lambda timeout=2: False)
    M.save("Panadol Extra 500 mg. Take 1 tablet every 6 hours. Do not exceed 8 tablets a day.", "text", "en",
           now=NOW - dt.timedelta(days=1, hours=2))
    M.save("شارع التحرير", "text", "ar", now=NOW - dt.timedelta(hours=3))
    M.save("Bus 356 to Maadi. Next bus in 12 minutes.", "text", "en", now=NOW - dt.timedelta(minutes=20))
    return M


def test_finds_the_right_read(mem):
    assert "Panadol" in mem.find("what was the dose on the panadol box?", NOW)[0]["text"]
    assert mem.find("اسم الشارع كان ايه", NOW)[0]["text"] == "شارع التحرير"
    assert "Bus 356" in mem.find("which bus?", NOW)[0]["text"]


def test_arabic_spelling_variants(mem):
    mem.save("دواء الضغط: قرص واحد بعد الفطار", "text", "ar", now=NOW - dt.timedelta(minutes=5))
    assert "الضغط" in mem.find("دوا الضغط كان مكتوب عليه ايه", NOW)[0]["text"]       # دواء / دوا


def test_day_hints(mem):
    yesterday = mem.find("what did I read yesterday?", NOW)
    assert yesterday and all("Panadol" in r["text"] for r in yesterday)
    assert all("Panadol" not in r["text"] for r in mem.find("كان مكتوب ايه النهارده", NOW))


def test_answer_without_model_reads_the_closest_text(mem):
    a = mem.answer("what was written on the panadol box?", "en", NOW)
    assert a.startswith("The closest thing I read was yesterday at 1:00 in the afternoon") and "500 mg" in a
    ar = mem.answer("اسم الشارع كان ايه؟", "ar", NOW)
    assert "النهارده الساعة 12:00 الضهر" in ar and "شارع التحرير" in ar


def test_answer_with_local_model(mem, monkeypatch):
    seen = {}
    monkeypatch.setattr(mem, "_ollama_ready", lambda timeout=2: True)

    def fake(messages):
        seen["system"] = messages[0]["content"]
        return "<think>x</think>Yesterday at 1:00: take 1 tablet every 6 hours, no more than 8 a day."
    monkeypatch.setattr(mem, "_chat", fake)
    a = mem.answer("how often do I take panadol?", "en", NOW)
    assert a.startswith("Yesterday at 1:00") and "<think>" not in a
    assert "Do not exceed 8 tablets" in seen["system"] and "ONLY the saved reads" in seen["system"]


def test_model_failure_falls_back(mem, monkeypatch):
    import urllib.error
    monkeypatch.setattr(mem, "_ollama_ready", lambda timeout=2: True)

    def boom(messages):
        raise urllib.error.URLError("down")
    monkeypatch.setattr(mem, "_chat", boom)
    assert "Bus 356" in mem.answer("which bus was it?", "en", NOW)


def test_same_page_twice_is_saved_once(mem):
    n = len(mem.recent(50))
    mem.save("Bus 356 to Maadi. Next bus in 12 minutes.", "text", "en", now=NOW - dt.timedelta(minutes=19))
    assert len(mem.recent(50)) == n


def test_old_reads_are_deleted(mem):
    mem.save("old leaflet", "text", "en", now=NOW - dt.timedelta(days=40))       # saved, then the cleanup runs
    mem.save("new page", "text", "en", now=NOW)
    texts = [r["text"] for r in mem.recent(50)]
    assert "old leaflet" not in texts and "new page" in texts


def test_summary_and_forget(mem):
    assert mem.summary("en", NOW).startswith("I read 2 things today. The last, today at 2:40 in the afternoon: Bus 356")
    assert mem.summary("ar", NOW).startswith("قريت 2 حاجات النهارده")
    assert mem.forget_all() == 3
    assert mem.answer("bus?", "en", NOW) == "I haven't read anything yet to remember."


def test_turned_off(mem, monkeypatch):
    monkeypatch.setattr(mem, "ENABLED", False)
    assert not mem.save("anything", "text", "en")
    assert mem.answer("bus?", "ar") == "ذاكرة القراية مقفولة."


def test_route(client, mem):
    r = client.post("/memory", data={"action": "ask", "q": "which bus?", "lang": "en"}).get_json()[0]
    assert r["mode"] == "memory" and "Bus 356" in r["result"]
    assert client.post("/memory", data={"action": "summary", "lang": "ar"}).get_json()[0]["result"].startswith("قريت")
    assert "3" in client.post("/memory", data={"action": "forget", "lang": "en"}).get_json()[0]["result"]
    assert client.get("/health").get_json()["modes"]["memory"] is True
