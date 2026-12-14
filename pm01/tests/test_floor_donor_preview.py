def test_only_previewed_commands_can_replace_the_default(tmp_path, monkeypatch):
    monkeypatch.setenv("PM01_WORK", str(tmp_path))
    from pm01.floor_donor_preview import choose

    def selected(accept):
        def predict(k):
            return {"completed": k in accept}

        key, checks = choose(["nearest", "left", "right"], predict)
        return key, [c["donor"] for c in checks]

    assert selected({"nearest", "right"}) == ("nearest", ["nearest"])
    assert selected({"left", "right"}) == ("left", ["nearest", "left"])
    assert selected(set()) == ("nearest", ["nearest", "left", "right"])
